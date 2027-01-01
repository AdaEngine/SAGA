import SAGATypes
import SAGABackend
import SAGAShaderIR

// Samplers and descriptor planning for buffers, sampled textures and storage textures.

struct VkSamplerCreateInfo {
    var sType: UInt32 = 31
    var pNext: UnsafeRawPointer?
    var flags: UInt32 = 0
    var magFilter: UInt32 = 0
    var minFilter: UInt32 = 0
    var mipmapMode: UInt32 = 0
    var addressModeU: UInt32 = 0
    var addressModeV: UInt32 = 0
    var addressModeW: UInt32 = 0
    var mipLodBias: Float = 0
    var anisotropyEnable: UInt32 = 0
    var maxAnisotropy: Float = 1
    var compareEnable: UInt32 = 0
    var compareOp: UInt32 = 0
    var minLod: Float = 0
    var maxLod: Float = 0
    var borderColor: UInt32 = 0
    var unnormalizedCoordinates: UInt32 = 0
}

struct VkDescriptorImageInfo {
    var sampler: UInt64 = 0
    var imageView: UInt64 = 0
    var imageLayout: UInt32 = VK.Image.layoutGeneral
}

struct DescriptorTotals {
    // Planning one list is synchronous. Its pinned resources and the slot order of a
    // given render pipeline cannot change before the plans have been recorded.
    var lastDraw = DrawBindings()
    var sets: UInt32 = 0
    var counts: [UInt32: UInt32] = [:]
    mutating func add(_ type: UInt32, _ count: UInt32 = 1) { counts[type, default: 0] += count }
}

/// One binding per layout slot, scoped to this submission. Buffer ranges are part
/// of the key. Image views and samplers have their own distinct resource IDs.
struct DrawBindings {
    private var pipeline: ResourceID?
    // Keep only the most recent complete set. Resources are pinned while the list is
    // planned and a pipeline ID fixes slot order, descriptor types and array elements.
    struct Material {
        let uniforms: [ComputeBindingSlot: StorageBufferBinding]
        let storage: [ComputeBindingSlot: StorageBufferBinding]
        let textures: [ComputeBindingSlot: ResourceID]
        let samplers: [ComputeBindingSlot: ResourceID]
        let writes: [VulkanDevice.DescriptorWrite]
    }

    var material: Material?
    var layoutCounts: [UInt32: UInt32] = [:]
    var buffers: [(source: StorageBufferBinding, write: VulkanDevice.DescriptorWrite)] = []
    var handles: [(source: ResourceID, write: VulkanDevice.DescriptorWrite)] = []

    mutating func begin(_ id: ResourceID) {
        guard id != pipeline else { return }
        pipeline = id
        material = nil
        layoutCounts.removeAll(keepingCapacity: true)
        buffers.removeAll(keepingCapacity: true)
        handles.removeAll(keepingCapacity: true)
    }

    mutating func remember(_ buffer: StorageBufferBinding, at index: Int, write: VulkanDevice.DescriptorWrite) {
        if index < buffers.count { buffers[index] = (buffer, write) }
        else { buffers.append((buffer, write)) }
    }

    mutating func remember(_ id: ResourceID, at index: Int, write: VulkanDevice.DescriptorWrite) {
        if index < handles.count { handles[index] = (id, write) }
        else { handles.append((id, write)) }
    }
}

extension VulkanDevice: SamplerBackendDevice {
    struct SamplerState {
        var descriptor: SamplerDescriptor
        var handle: UInt64
    }

    public func allocateSampler(id: ResourceID, descriptor: SamplerDescriptor) async throws {
        try requireActive()
        try descriptor.validate()
        guard samplers[id] == nil else { throw GPUError.validation("Duplicate Vulkan sampler") }
        var info = VkSamplerCreateInfo()
        info.magFilter = descriptor.magFilter.rawValue
        info.minFilter = descriptor.minFilter.rawValue
        info.mipmapMode = descriptor.mipmapFilter.rawValue
        func address(_ mode: SamplerAddressMode) -> UInt32 {
            switch mode { case .repeat: 0; case .mirrorRepeat: 1; case .clampToEdge: 2; case .clampToBorder: 3 }
        }
        info.addressModeU = address(descriptor.addressModeU)
        info.addressModeV = address(descriptor.addressModeV)
        info.addressModeW = address(descriptor.addressModeW)
        // The float border colors: transparent black, opaque black and opaque white (VkBorderColor 0, 2 and 4).
        switch descriptor.borderColor {
        case .transparentBlack?: info.borderColor = 0
        case .opaqueBlack?: info.borderColor = 2
        case .opaqueWhite?: info.borderColor = 4
        case nil: break
        }
        info.minLod = descriptor.lodMinClamp
        info.maxLod = descriptor.lodMaxClamp
        // Anisotropy needs an optional device feature this backend does not enable, so it clamps to 1.
        if let compare = descriptor.compare {
            info.compareEnable = 1
            info.compareOp = compare.rawValue
        }
        var handle: UInt64 = 0
        let g = native.g, device = native.device
        try vulkanCheck(withUnsafePointer(to: &info) { g.createSampler(device, UnsafeRawPointer($0), nil, &handle) },
                        "sampler creation")
        samplers[id] = SamplerState(descriptor: descriptor, handle: handle)
    }

    public func destroySampler(id: ResourceID) async { destroySamplerNow(id: id) }

    func destroySamplerNow(id: ResourceID) {
        if !quarantine.isEmpty { deferredDestruction.append { $0.destroySamplerNow(id: id) }; return }
        guard let sampler = samplers.removeValue(forKey: id) else { return }
        native.g.destroySampler(native.device, sampler.handle, nil)
    }
}

extension VulkanDevice {
    /// Resolves every buffer, texture and sampler binding of one draw or dispatch into descriptor writes.
    func planBindings(
        types: [ComputeBindingSlot: UInt32], buffers bufferBindings: [(slot: ComputeBindingSlot, usage: BufferUsage)],
        suppliedBuffers: [ComputeBindingSlot: StorageBufferBinding], sampledTextures: [ComputeBindingSlot],
        storageTextures: [ComputeBindingSlot], samplerSlots: [ComputeBindingSlot],
        textureResources: [ComputeBindingSlot: ResourceID], samplerResources: [ComputeBindingSlot: ResourceID],
        externalSlots: [ComputeBindingSlot] = [], accelerationSlots: [ComputeBindingSlot] = [],
        accelerationResources: [ComputeBindingSlot: ResourceID] = [:],
        additionalBuffers: [ComputeBindingSlot: StorageBufferBinding] = [:],
        renderPipeline: ResourceID? = nil, totals: inout DescriptorTotals
    ) throws -> [DescriptorWrite] {
        let cacheable = renderPipeline != nil && externalSlots.isEmpty && accelerationSlots.isEmpty
        if let renderPipeline {
            totals.lastDraw.begin(renderPipeline)
            if cacheable, let material = totals.lastDraw.material,
               material.uniforms == additionalBuffers, material.storage == suppliedBuffers,
               material.textures == textureResources, material.samplers == samplerResources {
                for (type, count) in totals.lastDraw.layoutCounts { totals.add(type, count) }
                return material.writes
            }
        }
        var writes: [DescriptorWrite] = []
        writes.reserveCapacity(bufferBindings.count + sampledTextures.count + storageTextures.count + samplerSlots.count
            + accelerationSlots.count + externalSlots.count * 4)
        for (slot, usage) in bufferBindings {
            guard let supplied = suppliedBuffers[slot] ?? additionalBuffers[slot] else {
                throw GPUError.validation("Missing Vulkan buffer binding")
            }
            let index = writes.count
            if renderPipeline != nil, index < totals.lastDraw.buffers.count, totals.lastDraw.buffers[index].source == supplied {
                let write = totals.lastDraw.buffers[index].write
                totals.add(write.type)
                writes.append(write)
                continue
            }
            guard let buffer = buffers[supplied.buffer], let type = types[slot] else {
                throw GPUError.validation("Missing Vulkan buffer binding")
            }
            let range = try supplied.range(in: buffer.descriptor, usage: usage)
            let limit = usage == .uniform ? native.limits.maxUniformBufferRange : native.limits.maxStorageBufferRange
            guard range.count <= UInt64(limit) else { throw GPUError.validation("Buffer binding exceeds the Vulkan device limit") }
            totals.add(type)
            let write = DescriptorWrite(set: Int(slot.group), binding: slot.binding, type: type, buffer: buffer.native.handle,
                                        offset: range.lowerBound, range: UInt64(range.count), arrayElement: slot.arrayElement ?? 0)
            if renderPipeline != nil { totals.lastDraw.remember(supplied, at: index, write: write) }
            writes.append(write)
        }
        // Textures and samplers immediately follow the buffers. They always occupy
        // one write each. External textures and acceleration structures stay on the
        // general path below, since they can expand to several different writes.
        func appendKnownHandle(_ id: ResourceID, at index: Int) -> Bool {
            guard renderPipeline != nil, index < totals.lastDraw.handles.count,
                  totals.lastDraw.handles[index].source == id else { return false }
            let write = totals.lastDraw.handles[index].write
            totals.add(write.type)
            writes.append(write)
            return true
        }
        func imageWrites(_ slots: [ComputeBindingSlot], usage: TextureUsage) throws {
            for slot in slots {
                guard let id = textureResources[slot] else { throw GPUError.validation("Missing or invalid Vulkan texture binding") }
                let index = writes.count - bufferBindings.count
                if appendKnownHandle(id, at: index) { continue }
                guard let texture = self.texture(for: id), texture.descriptor.usage.contains(usage),
                      let type = types[slot] else {
                    throw GPUError.validation("Missing or invalid Vulkan texture binding")
                }
                totals.add(type)
                let write = DescriptorWrite(
                    set: Int(slot.group), binding: slot.binding, type: type, buffer: 0, offset: 0, range: 0,
                    image: texture.image, imageFormat: texture.format.vk, imageAspect: imageAspect(texture), baseMip: texture.baseMip,
                    viewType: viewType(texture), baseLayer: texture.baseLayer,
                    layerCount: texture.viewLayers ?? (texture.descriptor.dimension == .d3 ? 1 : texture.descriptor.arrayLayerCount),
                    mipLevels: texture.viewMips ?? texture.descriptor.mipLevelCount, arrayElement: slot.arrayElement ?? 0)
                if renderPipeline != nil { totals.lastDraw.remember(id, at: index, write: write) }
                writes.append(write)
            }
        }
        try imageWrites(sampledTextures, usage: .textureBinding)
        try imageWrites(storageTextures, usage: .storageBinding)
        for slot in samplerSlots {
            guard let id = samplerResources[slot] else { throw GPUError.validation("Missing Vulkan sampler binding") }
            let index = writes.count - bufferBindings.count
            if appendKnownHandle(id, at: index) { continue }
            guard let sampler = samplers[id], let type = types[slot] else {
                throw GPUError.validation("Missing Vulkan sampler binding")
            }
            totals.add(type)
            let write = DescriptorWrite(set: Int(slot.group), binding: slot.binding, type: type, buffer: 0, offset: 0, range: 0,
                                        sampler: sampler.handle, arrayElement: slot.arrayElement ?? 0)
            if renderPipeline != nil { totals.lastDraw.remember(id, at: index, write: write) }
            writes.append(write)
        }
        for slot in accelerationSlots {
            guard let id = accelerationResources[slot], let structure = accelerationStructures[id] else {
                throw GPUError.validation("Missing Vulkan acceleration structure binding")
            }
            totals.add(Self.accelerationDescriptorType)
            writes.append(.init(set: Int(slot.group), binding: slot.binding, type: Self.accelerationDescriptorType, buffer: 0, offset: 0,
                                range: 0, accelerationStructure: structure.handle))
        }
        // An external texture is three plane images and a block of parameter words at derived binding numbers.
        for slot in externalSlots {
            guard let id = textureResources[slot], let external = externalTextures[id] else {
                throw GPUError.validation("Missing Vulkan external texture binding")
            }
            let bindings = ComputeShaderArtifact.ExternalTextureLayout.vulkanBindings(for: IRResourceBinding(group: slot.group, binding: slot.binding))
            for index in 0..<3 {
                let planeID = external.planes[index < external.planes.count ? index : 0]
                guard let texture = self.texture(for: planeID), texture.descriptor.usage.contains(.textureBinding) else {
                    throw GPUError.validation("Invalid Vulkan external texture plane")
                }
                totals.add(VK.DescriptorType.sampledImage)
                writes.append(.init(set: Int(slot.group), binding: bindings.planes[index], type: VK.DescriptorType.sampledImage, buffer: 0,
                                    offset: 0, range: 0, image: texture.image, imageFormat: texture.format.vk,
                                    imageAspect: imageAspect(texture), baseMip: texture.baseMip, viewType: viewType(texture),
                                    baseLayer: texture.baseLayer, layerCount: texture.viewLayers ?? texture.descriptor.arrayLayerCount,
                                    mipLevels: texture.viewMips ?? texture.descriptor.mipLevelCount))
            }
            totals.add(VK.DescriptorType.uniformBuffer)
            writes.append(.init(set: Int(slot.group), binding: bindings.parameters, type: VK.DescriptorType.uniformBuffer,
                                buffer: external.parameters.handle, offset: 0,
                                range: UInt64(ComputeShaderArtifact.ExternalTextureLayout.parameterByteSize)))
        }
        if cacheable {
            if totals.lastDraw.layoutCounts.isEmpty {
                for write in writes { totals.lastDraw.layoutCounts[write.type, default: 0] += 1 }
            }
            totals.lastDraw.material = .init(uniforms: additionalBuffers, storage: suppliedBuffers,
                                             textures: textureResources, samplers: samplerResources, writes: writes)
        }
        return writes
    }

    /// `planBindings` for a pipeline that binds only buffers, reading the supplied bindings straight from a command list.
    func planBufferBindings(
        _ pipeline: Pipeline, supplied: ArraySlice<CommandList.Binding>, totals: inout DescriptorTotals
    ) throws -> [DescriptorWrite] {
        var writes: [DescriptorWrite] = []
        writes.reserveCapacity(pipeline.bufferBindings.count)
        for (slot, usage) in pipeline.bufferBindings {
            guard let binding = supplied.first(where: { $0.slot == slot }), let buffer = buffers[binding.buffer],
                  let type = pipeline.descriptorTypes[slot] else {
                throw GPUError.validation("Missing Vulkan buffer binding")
            }
            let range = try StorageBufferBinding(buffer: binding.buffer, offset: binding.offset, size: binding.size)
                .range(in: buffer.descriptor, usage: usage)
            let limit = usage == .uniform ? native.limits.maxUniformBufferRange : native.limits.maxStorageBufferRange
            guard range.count <= UInt64(limit) else { throw GPUError.validation("Buffer binding exceeds the Vulkan device limit") }
            totals.add(type)
            writes.append(.init(set: Int(slot.group), binding: slot.binding, type: type, buffer: buffer.native.handle,
                                offset: range.lowerBound, range: UInt64(range.count), arrayElement: slot.arrayElement ?? 0))
        }
        return writes
    }

    struct DescriptorSetKey: Hashable {
        let layout: UInt64
        let writes: [DescriptorWrite]

        // A layout fixes the order and types of these writes. Hash the varying
        // resource data only. Equality still compares the complete descriptor.
        func hash(into hasher: inout Hasher) {
            hasher.combine(layout)
            hasher.combine(writes.count)
            for write in writes {
                switch write.type {
                case VK.DescriptorType.uniformBuffer, VK.DescriptorType.storageBuffer:
                    hasher.combine(write.buffer)
                    hasher.combine(write.offset)
                    hasher.combine(write.range)
                case VK.DescriptorType.sampledImage, VK.DescriptorType.storageImage:
                    hasher.combine(write.image)
                    hasher.combine(write.baseMip)
                    hasher.combine(write.baseLayer)
                    hasher.combine(write.mipLevels)
                    hasher.combine(write.layerCount)
                case VK.DescriptorType.sampler:
                    hasher.combine(write.sampler)
                default:
                    hasher.combine(write)
                }
            }
        }
    }

    /// Each binding configuration is immutable for the life of its batch.
    func bindDescriptors(commandBuffer: UInt, bindPoint: UInt32, layout: UInt64, setLayouts: [UInt64],
                         writes writeList: [DescriptorWrite], batch: inout PendingBatch) throws {
        guard !setLayouts.isEmpty else { return }
        let f = native.f, device = native.device
        func bind(_ sets: [UInt64]) {
            sets.withUnsafeBufferPointer {
                f.cmdBindDescriptorSets(commandBuffer, bindPoint, layout, 0, UInt32($0.count), $0.baseAddress!, 0, nil)
            }
        }
        let key = DescriptorSetKey(layout: layout, writes: writeList)
        if let sets = batch.descriptorSets[key] {
            bind(sets)
            return
        }
        var sets = [UInt64](repeating: 0, count: setLayouts.count)
        let pool = batch.descriptorPool
        try setLayouts.withUnsafeBufferPointer { layouts in
            var info = VkDescriptorSetAllocateInfo()
            info.descriptorPool = pool
            info.descriptorSetCount = UInt32(layouts.count)
            info.pSetLayouts = layouts.baseAddress
            try vulkanCheck(withUnsafePointer(to: &info) { f.allocateDescriptorSets(device, UnsafeRawPointer($0), &sets) },
                            "descriptor set allocation")
        }
        let accelerationHandles = writeList.map(\.accelerationStructure)
        var accelerationInfos = [VkWriteDescriptorSetAccelerationStructure](repeating: .init(), count: writeList.count)
        var bufferInfos = [VkDescriptorBufferInfo](repeating: .init(), count: writeList.count)
        var imageInfos = [VkDescriptorImageInfo](repeating: .init(), count: writeList.count)
        for (index, write) in writeList.enumerated() {
            switch write.type {
            case VK.DescriptorType.sampler:
                imageInfos[index].sampler = write.sampler
            case VK.DescriptorType.sampledImage, VK.DescriptorType.storageImage:
                var info = VkImageViewCreateInfo()
                info.image = write.image
                info.format = write.imageFormat
                info.viewType = write.viewType
                info.subresourceRange = VkImageSubresourceRange(aspectMask: write.imageAspect, baseMipLevel: write.baseMip,
                    levelCount: write.type == VK.DescriptorType.sampledImage ? write.mipLevels : 1,
                    baseArrayLayer: write.baseLayer, layerCount: write.layerCount)
                imageInfos[index].imageView = try batchImageView(info, batch: &batch)
            default:
                bufferInfos[index] = VkDescriptorBufferInfo(buffer: write.buffer, offset: write.offset, range: write.range)
            }
        }
        accelerationHandles.withUnsafeBufferPointer { handles in
            for index in accelerationInfos.indices where writeList[index].type == Self.accelerationDescriptorType {
                accelerationInfos[index].pAccelerationStructures = UnsafeRawPointer(handles.baseAddress! + index)
            }
            bufferInfos.withUnsafeBufferPointer { bufferPointer in
                imageInfos.withUnsafeBufferPointer { imagePointer in
                    accelerationInfos.withUnsafeBufferPointer { accelerationPointer in
                        let writes = writeList.enumerated().map { index, write in
                            var native = VkWriteDescriptorSet()
                            native.dstSet = sets[write.set]
                            native.dstBinding = write.binding
                            native.dstArrayElement = write.arrayElement
                            native.descriptorType = write.type
                            switch write.type {
                            case VK.DescriptorType.sampler, VK.DescriptorType.sampledImage, VK.DescriptorType.storageImage:
                                native.pImageInfo = UnsafeRawPointer(imagePointer.baseAddress! + index)
                            case Self.accelerationDescriptorType:
                                native.pNext = UnsafeRawPointer(accelerationPointer.baseAddress! + index)
                            default:
                                native.pBufferInfo = bufferPointer.baseAddress! + index
                            }
                            return native
                        }
                        writes.withUnsafeBufferPointer {
                            f.updateDescriptorSets(device, UInt32($0.count), UnsafeRawPointer($0.baseAddress), 0, nil)
                        }
                    }
                }
            }
        }
        batch.descriptorSets[key] = sets
        bind(sets)
    }
}

/// Descriptor types of the plane images and parameter block of each external texture slot.
func vulkanExternalDescriptorTypes(_ slots: [ComputeBindingSlot]) -> [ComputeBindingSlot: UInt32] {
    var types: [ComputeBindingSlot: UInt32] = [:]
    for slot in slots {
        let bindings = ComputeShaderArtifact.ExternalTextureLayout.vulkanBindings(for: IRResourceBinding(group: slot.group, binding: slot.binding))
        for binding in bindings.planes { types[ComputeBindingSlot(group: slot.group, binding: binding)] = VK.DescriptorType.sampledImage }
        types[ComputeBindingSlot(group: slot.group, binding: bindings.parameters)] = VK.DescriptorType.uniformBuffer
    }
    return types
}

/// Descriptor types for the texture and sampler bindings of a pipeline, or an error for layouts Vulkan cannot express yet.
func vulkanHandleDescriptorTypes(
    sampled: [SampledTextureRequirement], storage: [StorageTextureRequirement], samplers: [SamplerRequirement]
) throws -> [ComputeBindingSlot: UInt32] {
    var types: [ComputeBindingSlot: UInt32] = [:]
    for texture in sampled {
        guard !texture.isMultisampled else {
            throw GPUError.unsupported("Vulkan supports single-sampled 2D, array, cube and 3D sampled textures only")
        }
        types[texture.slot] = VK.DescriptorType.sampledImage
    }
    for texture in storage {
        guard texture.dimension != .cube, texture.dimension != .cubeArray, vulkanFormat(texture.format) != nil else {
            throw GPUError.unsupported("Vulkan supports 2D storage textures in core formats only")
        }
        types[texture.slot] = VK.DescriptorType.storageImage
    }
    for sampler in samplers {
        types[sampler.slot] = VK.DescriptorType.sampler
    }
    return types
}

/// Layout bindings of one descriptor set. Binding-array elements share a binding whose count is the array length.
func vulkanLayoutBindings(types: [ComputeBindingSlot: UInt32], group: Int, stages: UInt32) -> [VkDescriptorSetLayoutBinding] {
    var counts: [UInt32: (type: UInt32, count: UInt32)] = [:]
    for (slot, type) in types where Int(slot.group) == group {
        var entry = counts[slot.binding] ?? (type, 0)
        entry.count = max(entry.count, (slot.arrayElement ?? 0) + 1)
        counts[slot.binding] = entry
    }
    return counts.map {
        VkDescriptorSetLayoutBinding(binding: $0.key, descriptorType: $0.value.type, descriptorCount: $0.value.count,
                                     stageFlags: stages)
    }.sorted { $0.binding < $1.binding }
}
