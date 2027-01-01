import Dispatch
import SAGATypes
import SAGABackend
import SAGAShaderIR
import SAGACompiler

/// Owns the Vulkan logical device and its single compute-capable queue. Every public Vulkan object
/// in `VulkanDevice` is destroyed through this handle's functions, and the device outlives them.
final class VulkanNativeDevice: Sendable {
    let instance: VulkanInstance
    let physical: UInt
    let limits: VulkanPhysicalLimits
    let device: UInt
    let queue: UInt
    let queueFamily: UInt32
    /// vkCmdDrawMeshTasksEXT, present only when mesh shaders are enabled.
    let drawMeshTasks: (@convention(c) (UInt, UInt32, UInt32, UInt32) -> Void)?
    let drawMeshTasksIndirect: (@convention(c) (UInt, UInt64, UInt64, UInt32, UInt32) -> Void)?
    /// vkCmdDrawIndirectCountKHR and vkCmdDrawIndexedIndirectCountKHR, present when the extension is enabled.
    let drawIndirectCount: (@convention(c) (UInt, UInt64, UInt64, UInt64, UInt64, UInt32, UInt32) -> Void)?
    let drawIndexedIndirectCount: (@convention(c) (UInt, UInt64, UInt64, UInt64, UInt64, UInt32, UInt32) -> Void)?
    /// Whether ray queries are enabled: buffers then carry device addresses and structures can be built.
    let deviceAddresses: Bool
    /// Whether ray hits can return triangle vertex positions; structures are then built with data access allowed.
    let positionFetch: Bool
    let fifoLatestReady: Bool
    let ray: VulkanRayFunctions?

    var f: VulkanFunctions { instance.functions }
    let graphics: VulkanGraphicsFunctions

    init(adapter: VulkanAdapter, swapchain: Bool = false, provider: (any VulkanCreationProvider)? = nil) throws {
        let support = adapter.limits.featureSupport
        if swapchain, !support.deviceExtensions.contains(VKPresent.swapchainExtension) {
            throw GPUError.unsupported("The Vulkan device does not support presentation")
        }
        var deviceExtensions = swapchain ? [VKPresent.swapchainExtension] : []
        let chain = VulkanFeatureChain()
        chain.setCore(0, 1)  // robustBufferAccess: out-of-range buffer fetches return zero or are discarded
        for index in VulkanFeatureSupport.enabledCoreFeatures where support.core[index] != 0 { chain.setCore(index, 1) }
        if support.multiview { chain.multiview = 1 }
        if support.canEnableFloat16 {
            chain.float16 = 1
            chain.storage16 = 1
            if support.int8 { chain.int8 = 1 }
            deviceExtensions.append(VulkanFeatureSupport.float16Extension)
        }
        if support.canEnableCooperativeMatrix {
            chain.cooperativeMatrix = 1
            chain.vulkanMemoryModel = 1
            deviceExtensions.append(VulkanFeatureSupport.cooperativeExtension)
            if support.deviceExtensions.contains(VulkanFeatureSupport.memoryModelExtension) {
                deviceExtensions.append(VulkanFeatureSupport.memoryModelExtension)
            }
        }
        if support.canEnableMeshShaders {
            chain.meshShader = 1
            if support.taskShader { chain.taskShader = 1 }
            deviceExtensions.append(VulkanFeatureSupport.meshExtension)
            // SPIR-V 1.4 is core in Vulkan 1.2 and an extension before that.
            for name in ["VK_KHR_spirv_1_4", "VK_KHR_shader_float_controls"] where support.deviceExtensions.contains(name) {
                deviceExtensions.append(name)
            }
        }
        if support.canEnableRayQuery {
            chain.bufferDeviceAddress = 1
            chain.accelerationStructure = 1
            chain.rayQuery = 1
            for name in VulkanFeatureSupport.rayQueryExtensions where !deviceExtensions.contains(name) { deviceExtensions.append(name) }
        }
        if support.canEnableASTCHDR {
            chain.astcHDR = 1
            deviceExtensions.append(VulkanFeatureSupport.astcHDRExtension)
        }
        if support.canEnablePositionFetch {
            chain.rayPositionFetch = 1
            deviceExtensions.append(VulkanFeatureSupport.positionFetchExtension)
        }
        if swapchain, support.fifoLatestReady, let extensionName = VKPresent.fifoLatestReadyExtension(in: support.deviceExtensions) {
            fifoLatestReady = true
            chain.fifoLatestReady = 1
            deviceExtensions.append(extensionName)
        } else {
            fifoLatestReady = false
        }
        chain.relink(float16: support.canEnableFloat16, cooperative: support.canEnableCooperativeMatrix,
                     mesh: support.canEnableMeshShaders, rayQuery: support.canEnableRayQuery,
                     positionFetch: support.canEnablePositionFetch, astcHDR: support.canEnableASTCHDR, fifoLatestReady: fifoLatestReady)
        deviceAddresses = support.canEnableRayQuery
        positionFetch = support.canEnablePositionFetch
        instance = adapter.instance
        physical = adapter.physical
        var meshDraw: (@convention(c) (UInt, UInt32, UInt32, UInt32) -> Void)?
        if support.canEnableMeshShaders, let library = VulkanLibrary.open(), let address = library.symbol("vkGetInstanceProcAddr") {
            let getProc = unsafeBitCast(address, to: GetInstanceProcAddr.self)
            if let draw = getProc(adapter.instance.handle, "vkCmdDrawMeshTasksEXT") {
                meshDraw = unsafeBitCast(draw, to: (@convention(c) (UInt, UInt32, UInt32, UInt32) -> Void).self)
            }
        }
        drawMeshTasks = meshDraw
        var meshIndirect: (@convention(c) (UInt, UInt64, UInt64, UInt32, UInt32) -> Void)?
        if support.canEnableMeshShaders, let library = VulkanLibrary.open(), let address = library.symbol("vkGetInstanceProcAddr") {
            let getProc = unsafeBitCast(address, to: GetInstanceProcAddr.self)
            if let draw = getProc(adapter.instance.handle, "vkCmdDrawMeshTasksIndirectEXT") {
                meshIndirect = unsafeBitCast(draw, to: (@convention(c) (UInt, UInt64, UInt64, UInt32, UInt32) -> Void).self)
            }
        }
        drawMeshTasksIndirect = meshIndirect
        var countDraw: (@convention(c) (UInt, UInt64, UInt64, UInt64, UInt64, UInt32, UInt32) -> Void)?
        var countDrawIndexed: (@convention(c) (UInt, UInt64, UInt64, UInt64, UInt64, UInt32, UInt32) -> Void)?
        if support.deviceExtensions.contains(VulkanFeatureSupport.drawIndirectCountExtension),
           let library = VulkanLibrary.open(), let address = library.symbol("vkGetInstanceProcAddr") {
            let getProc = unsafeBitCast(address, to: GetInstanceProcAddr.self)
            typealias CountDraw = @convention(c) (UInt, UInt64, UInt64, UInt64, UInt64, UInt32, UInt32) -> Void
            if let plain = getProc(adapter.instance.handle, "vkCmdDrawIndirectCountKHR"),
               let indexed = getProc(adapter.instance.handle, "vkCmdDrawIndexedIndirectCountKHR") {
                countDraw = unsafeBitCast(plain, to: CountDraw.self)
                countDrawIndexed = unsafeBitCast(indexed, to: CountDraw.self)
                deviceExtensions.append(VulkanFeatureSupport.drawIndirectCountExtension)
            }
        }
        drawIndirectCount = countDraw
        drawIndexedIndirectCount = countDrawIndexed
        deviceExtensions += VulkanExtensionRequest.accepted(
            VulkanExtensionRequest.requestedDevice, available: support.deviceExtensions, alreadyEnabled: Set(deviceExtensions)
        ).enabled
        graphics = try VulkanGraphicsFunctions(instance: adapter.instance)
        limits = adapter.limits
        queueFamily = adapter.queueFamily
        var priority: Float = 1
        var handle: UInt = 0
        let result: VkResult = withUnsafePointer(to: &priority) { priorityPointer in
            var queueInfo = VkDeviceQueueCreateInfo()
            queueInfo.queueFamilyIndex = adapter.queueFamily
            queueInfo.queueCount = 1
            queueInfo.pQueuePriorities = priorityPointer
            return withUnsafePointer(to: &queueInfo) { queuePointer in
                var info = VkDeviceCreateInfo()
                info.pNext = UnsafeRawPointer(chain.features2)
                info.queueCreateInfoCount = 1
                info.pQueueCreateInfos = UnsafeRawPointer(queuePointer)
                return withCStringArray(deviceExtensions) { names in
                    info.enabledExtensionCount = UInt32(deviceExtensions.count)
                    info.ppEnabledExtensionNames = UnsafeRawPointer(names)
                    return withUnsafePointer(to: &info) {
                        if let provider { return provider.createDevice(adapter.physical, $0, &handle) }
                        return adapter.instance.functions.createDevice(adapter.physical, UnsafeRawPointer($0), nil, &handle)
                    }
                }
            }
        }
        withExtendedLifetime(chain) {}
        try vulkanCheck(result, "device creation")
        device = handle
        var queueHandle: UInt = 0
        adapter.instance.functions.getDeviceQueue(handle, adapter.queueFamily, 0, &queueHandle)
        queue = queueHandle
        ray = deviceAddresses ? VulkanRayFunctions(instance: adapter.instance) : nil
    }

    deinit {
        _ = f.deviceWaitIdle(device)
        f.destroyDevice(device, nil)
    }

    /// Picks a host-visible coherent memory type allowed by `typeBits`, preferring device-local memory.
    func hostMemoryType(typeBits: UInt32, forReadback: Bool = false, forStaging: Bool = false) -> UInt32? {
        if forStaging {
            // Uploads are written once by the CPU and read once by the GPU: system memory keeps them out of the
            // small device-local BAR window and avoids slow CPU access to it.
            let wanted = VK.MemoryProperty.hostVisible | VK.MemoryProperty.hostCoherent
            for (index, flags) in limits.memoryTypeFlags.enumerated()
            where typeBits & (1 << UInt32(index)) != 0 && flags & wanted == wanted && flags & VK.MemoryProperty.deviceLocal == 0 {
                return UInt32(index)
            }
        }
        if forReadback {
            // CPU reads from uncached or device-local (BAR) memory crawl over PCIe, so readbacks want cached system memory.
            let cached = VK.MemoryProperty.hostVisible | VK.MemoryProperty.hostCoherent | VK.MemoryProperty.hostCached
            for (index, flags) in limits.memoryTypeFlags.enumerated()
            where typeBits & (1 << UInt32(index)) != 0 && flags & cached == cached { return UInt32(index) }
        }
        let wanted = VK.MemoryProperty.hostVisible | VK.MemoryProperty.hostCoherent
        var fallback: UInt32?
        for (index, flags) in limits.memoryTypeFlags.enumerated()
        where typeBits & (1 << UInt32(index)) != 0 && flags & wanted == wanted {
            if flags & VK.MemoryProperty.deviceLocal != 0 { return UInt32(index) }
            fallback = fallback ?? UInt32(index)
        }
        return fallback
    }
}

/// A host-visible, persistently mapped, zero-initialized buffer.
struct VulkanHostBuffer {
    let handle: UInt64
    let memory: UInt64
    let size: UInt64
    let allocationSize: UInt64
    let mapped: UnsafeMutableRawPointer
}

extension VulkanNativeDevice {
    /// `forReadback` picks cached memory for CPU reads, `forStaging` picks system memory for CPU writes, and `zeroed: false`
    /// skips the clear for buffers that are fully written before anything reads them.
    func makeHostBuffer(size requested: UInt64, forReadback: Bool = false, forStaging: Bool = false,
                        zeroed: Bool = true) throws -> VulkanHostBuffer {
        let size = max(4, (requested + 3) & ~3)
        var info = VkBufferCreateInfo()
        info.size = size
        info.usage = VK.BufferUsage.transferSource | VK.BufferUsage.transferDestination | VK.BufferUsage.storageBuffer |
            VK.BufferUsage.uniformBuffer | VK.BufferUsage.indirectBuffer | VK.BufferUsage.indexBuffer | VK.BufferUsage.vertexBuffer
        // Structure builds read vertex and index data by address, and structures live in storage buffers.
        if deviceAddresses { info.usage |= 0x20000 | 0x80000 | 0x100000 }
        var buffer: UInt64 = 0
        try vulkanCheck(withUnsafePointer(to: &info) { f.createBuffer(device, UnsafeRawPointer($0), nil, &buffer) }, "buffer creation")
        var requirements = VkMemoryRequirements()
        f.getBufferMemoryRequirements(device, buffer, &requirements)
        guard let type = hostMemoryType(typeBits: requirements.memoryTypeBits, forReadback: forReadback, forStaging: forStaging) else {
            f.destroyBuffer(device, buffer, nil)
            throw GPUError.unsupported("Vulkan device has no host-visible coherent memory")
        }
        var allocation = VkMemoryAllocateInfo()
        allocation.allocationSize = requirements.size
        allocation.memoryTypeIndex = type
        var memory: UInt64 = 0
        // VkMemoryAllocateFlagsInfo with VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT.
        var flagsInfo: [UInt32] = [1000060000, 0, 0, 0, 2, 0]
        let allocated: VkResult = flagsInfo.withUnsafeMutableBytes { flags in
            if deviceAddresses { allocation.pNext = UnsafeRawPointer(flags.baseAddress) }
            return withUnsafePointer(to: &allocation) { f.allocateMemory(device, UnsafeRawPointer($0), nil, &memory) }
        }
        guard allocated == VK.success else {
            f.destroyBuffer(device, buffer, nil)
            try vulkanCheck(allocated, "memory allocation")
            throw GPUError.outOfMemory
        }
        var mapped: UnsafeMutableRawPointer?
        let bound = f.bindBufferMemory(device, buffer, memory, 0)
        let mappedResult = bound == VK.success ? f.mapMemory(device, memory, 0, VK.wholeSize, 0, &mapped) : bound
        guard mappedResult == VK.success, let mapped else {
            f.freeMemory(device, memory, nil)
            f.destroyBuffer(device, buffer, nil)
            try vulkanCheck(mappedResult, "memory mapping")
            throw GPUError.backendFailure("Vulkan returned no mapping")
        }
        if zeroed { mapped.initializeMemory(as: UInt8.self, repeating: 0, count: Int(requirements.size)) }
        return VulkanHostBuffer(handle: buffer, memory: memory, size: size, allocationSize: requirements.size, mapped: mapped)
    }

    func destroy(_ buffer: VulkanHostBuffer) {
        f.unmapMemory(device, buffer.memory)
        f.destroyBuffer(device, buffer.handle, nil)
        f.freeMemory(device, buffer.memory, nil)
    }
}

/// Vulkan runtime backend for Windows, Linux and Android: SPIR-V compute pipelines over storage and
/// uniform buffers, direct dispatch, buffer copies, clears and readback.
///
/// Buffers use host-visible coherent memory in this slice. Textures, samplers, render passes,
/// indirect dispatch, immediates, queries and presentation are rejected with `GPUError.unsupported`.
public actor VulkanDevice: ComputeAccelerationStructureBackendDevice, PlanarExternalTextureBackendDevice, PipelinedCommandBackendDevice {
    public nonisolated let capabilities: DeviceCapabilities
    public nonisolated let adapterName: String
    public nonisolated let adapterKind: VulkanAdapterKind
    public nonisolated let supportsPresentation: Bool
    public nonisolated let supportsPipelinedCommands: Bool
    var submissions = VulkanSubmissionWindow()
    var submissionWaiters: [CheckedContinuation<Void, Never>] = []

    struct Buffer {
        var descriptor: BufferDescriptor
        var native: VulkanHostBuffer
    }

    /// A class so that copying a plan into the operation list is one retain, not one per field.
    final class Pipeline {
        var model: ComputePipeline
        var module: UInt64
        var setLayouts: [UInt64]
        var layout: UInt64
        var pipeline: UInt64
        /// Descriptor type of every buffer binding, indexed by set then binding.
        var descriptorTypes: [ComputeBindingSlot: UInt32]
        /// Slot lists of the model, derived once so each dispatch does not rebuild them.
        var bufferBindings: [(slot: ComputeBindingSlot, usage: BufferUsage)] = []
        var sampledTextureSlots: [ComputeBindingSlot] = []
        var storageTextureSlots: [ComputeBindingSlot] = []
        var samplerSlots: [ComputeBindingSlot] = []
        var externalSlots: [ComputeBindingSlot] = []
        var accelerationSlots: [ComputeBindingSlot] = []
        var hasNoBindings = false

        init(model: ComputePipeline, module: UInt64, setLayouts: [UInt64], layout: UInt64, pipeline: UInt64,
             descriptorTypes: [ComputeBindingSlot: UInt32]) {
            self.model = model; self.module = module; self.setLayouts = setLayouts; self.layout = layout
            self.pipeline = pipeline; self.descriptorTypes = descriptorTypes
        }
    }

    let native: VulkanNativeDevice
    let adapter: VulkanAdapter
    var presenter: VulkanPresenter?
    /// Presenters of surfaces attached after creation, keyed by the id `addSurface` returned.
    var extraPresenters: [UInt32: VulkanPresenter] = [:]
    var nextSurfaceID: UInt32 = 1
    let timeout: Duration
    var buffers: [ResourceID: Buffer] = [:]
    var mappings: [ResourceID: BufferMapMode] = [:]
    var pipelines: [ResourceID: Pipeline] = [:]
    var textures: [ResourceID: Texture] = [:]
    var renderPipelines: [ResourceID: RenderPipelineState] = [:]
    var meshPipelinesWithTask: [ResourceID: Bool] = [:]
    /// External textures: plane resources and the host buffer of parameter words that a descriptor points at.
    struct ExternalTextureState {
        var planes: [ResourceID]
        var parameters: VulkanHostBuffer
    }
    var externalTextures: [ResourceID: ExternalTextureState] = [:]
    var samplers: [ResourceID: SamplerState] = [:]
    var textureViews: [ResourceID: TextureViewState] = [:]
    var querySets: [ResourceID: VulkanQuerySetState] = [:]
    var cachedValidator: Pipeline?
    var cachedIndexSanitizer: Pipeline?
    var multiDrawValidator: Pipeline?
    var accelerationStructures: [ResourceID: AccelerationStructureState] = [:]
    var cachedDrawValidator: Pipeline?
    var terminal = false
    var quarantine: [UInt64: QuarantinedSubmission] = [:]
    var deferredDestruction: [(isolated VulkanDevice) -> Void] = []
    /// Command pools and fences of retired batches. Creating and destroying them per submission dominates tiny submissions.
    var idleCommandPools: [(pool: UInt64, buffer: UInt)] = []
    var idleFences: [UInt64] = []
    var idleDispatchRecording: DispatchRecording?
    var pendingDispatchRecording: PendingDispatchRecording?
    /// Staging and readback buffers of retired batches. They are never cleared: every byte is written before it is read.
    var idleStaging: [VulkanHostBuffer] = []
    var idleReadback: [VulkanHostBuffer] = []
    #if DEBUG
    var lastRenderPassCount = 0
    var beforeFenceWaitForTesting: (@Sendable () async -> Void)?
    var fenceFailureForTesting: GPUError?
    var beforeFencePollForTesting: (@Sendable () async -> Void)?
    var quarantinedReleasesForTesting = 0
    var lastImageViewCount = 0
    var lastGraphicsPipelineBindCount = 0
    var lastDescriptorSetCapacity: UInt32 = 0
    #endif
    /// Retired resource buffers keyed by their native capacity. SAGA exposes freshly zeroed storage for every new ID.
    private var idleResourceBuffers: [UInt64: [VulkanHostBuffer]] = [:]
    private var idleResourceBufferBytes: UInt64 = 0
    private var idleResourceBufferCount = 0
    private static let idleResourceBufferByteLimit: UInt64 = 8 * 1024 * 1024
    private static let idleResourceBufferCountLimit = 256

    init(adapter: VulkanAdapter, timeout: Duration, surface: VulkanSurfaceTarget? = nil, enablePresentation: Bool = false,
         provider: (any VulkanCreationProvider)? = nil,
         pipelineCommands: Bool? = nil) throws {
        let presentable = surface != nil || enablePresentation
        supportsPipelinedCommands = pipelineCommands ?? VulkanSubmissionWindow.requested(presentable: presentable)
        native = try VulkanNativeDevice(adapter: adapter, swapchain: presentable, provider: provider)
        self.adapter = adapter
        supportsPresentation = presentable
        if let surface { presenter = try VulkanPresenter(adapter: adapter, target: surface) }
        self.timeout = timeout
        adapterName = adapter.name
        adapterKind = adapter.kind
        let limits = adapter.limits
        let largestHeap = limits.heapSizes.enumerated().filter { limits.heapIsDeviceLocal[$0.offset] }.map(\.element).max()
            ?? limits.heapSizes.max() ?? 0
        let (cx, cy, cz) = limits.maxComputeWorkGroupCount
        let (sx, sy, sz) = limits.maxComputeWorkGroupSize
        var features: Set<GPUFeature> = []
        if limits.timestampsSupported { features.insert(.timestampQuery) }
        if limits.float32Filterable { features.insert(.float32Filterable) }
        if limits.float32Blendable { features.insert(.float32Blendable) }
        features.insert(.addressModeClampToBorder)  // core Vulkan: border colors need no extension for the fixed palette
        let support = limits.featureSupport
        if support.core[13] != 0 { features.formUnion([.polygonModeLine, .polygonModePoint]) }
        if support.core[9] != 0 { features.insert(.multiDrawIndirect) }
        if native.drawIndirectCount != nil, native.drawIndexedIndirectCount != nil { features.insert(.multiDrawIndirectCount) }
        if support.core[41] != 0 { features.insert(.shaderInt16) }
        if support.core[40] != 0 { features.insert(.shaderInt64) }
        if support.canEnableFloat16 { features.insert(.shaderF16) }
        if support.supportsSubgroups { features.insert(.subgroups) }
        if support.canEnableMeshShaders, support.meshLimits.meshInvocations > 0 { features.insert(.meshShaders) }
        if support.canEnableRayQuery { features.insert(.rayQuery) }
        let meshEnabled = features.contains(.meshShaders)
        if support.canEnableCooperativeMatrix, support.supportsSubgroups { features.insert(.cooperativeMatrix) }
        let multiviewViews = support.multiview ? min(support.maxMultiviewViewCount, 32) : 0
        if multiviewViews > 1 { features.formUnion([.multiview, .selectiveMultiview]) }
        if support.core[22] != 0 { features.insert(.textureCompressionBC) }
        if support.core[20] != 0 { features.insert(.textureCompressionETC2) }
        if support.core[21] != 0 { features.insert(.textureCompressionASTC) }
        if support.canEnableASTCHDR { features.insert(.textureCompressionASTCHDR) }
        if limits.depthStencilFormats.contains(130) { features.insert(.depth32FloatStencil8) }
        capabilities = try DeviceCapabilities(
            maxBufferSize: min(UInt64(limits.maxStorageBufferRange), largestHeap / 2), features: features,
            maxTextureDimension2D: limits.maxImageDimension2D,
            timestampPeriodNanoseconds: limits.timestampsSupported ? Double(limits.timestampPeriod) : 1,
            maxImmediateSize: min(limits.maxPushConstantsSize, 256) & ~3,
            subgroupSizeRange: limits.featureSupport.supportsSubgroups
                ? limits.featureSupport.subgroupSize...limits.featureSupport.subgroupSize : nil,
            maxComputeWorkgroupStorageSize: limits.maxComputeSharedMemorySize,
            maxComputeInvocationsPerWorkgroup: limits.maxComputeWorkGroupInvocations,
            maxComputeWorkgroupSize: DispatchWorkgroups(x: sx, y: sy, z: sz),
            maxComputeWorkgroupsPerDimension: min(cx, cy, cz),
            maxVertexAttributes: min(limits.maxVertexInputAttributes, 16),
            maxVertexBuffers: min(limits.maxVertexInputBindings, 8),
            maxColorAttachments: min(limits.maxFragmentOutputAttachments, 8),
            // Vulkan has no per-sample byte limit; this allows every one of the eight attachments to be RGBA32F.
            maxColorAttachmentBytesPerSample: 128,
            maxMultiviewViewCount: multiviewViews > 1 ? multiviewViews : 0,
            cooperativeMatrixProperties: features.contains(.cooperativeMatrix) ? support.cooperativeProperties : [],
            maxTaskWorkgroupTotalCount: meshEnabled ? support.meshLimits.taskTotal : nil,
            maxTaskWorkgroupsPerDimension: meshEnabled ? support.meshLimits.taskCount : nil,
            maxMeshWorkgroupTotalCount: meshEnabled ? support.meshLimits.meshTotal : nil,
            maxMeshWorkgroupsPerDimension: meshEnabled ? support.meshLimits.meshCount : nil,
            maxTaskInvocationsPerWorkgroup: meshEnabled ? support.meshLimits.taskInvocations : nil,
            maxTaskInvocationsPerDimension: meshEnabled ? support.meshLimits.taskSize : nil,
            maxMeshInvocationsPerWorkgroup: meshEnabled ? support.meshLimits.meshInvocations : nil,
            maxMeshInvocationsPerDimension: meshEnabled ? support.meshLimits.meshSize : nil,
            maxTaskPayloadSize: meshEnabled ? support.meshLimits.taskPayload : nil,
            maxMeshOutputVertices: meshEnabled ? support.meshLimits.outputVertices : 256,
            maxMeshOutputPrimitives: meshEnabled ? support.meshLimits.outputPrimitives : 256)
    }

    func requireActive() throws {
        guard !terminal else { throw GPUError.deviceLost("Vulkan device is terminal after a command failure or timeout") }
    }

    public func resourceCountsForTesting() -> (buffers: Int, pipelines: Int) { (buffers.count, pipelines.count) }

    // MARK: Buffers

    public func allocateBuffer(id: ResourceID, descriptor: BufferDescriptor) throws {
        try requireActive()
        try descriptor.validate(against: capabilities)
        guard buffers[id] == nil else { throw GPUError.validation("Duplicate Vulkan buffer") }
        let storage = try acquireBufferStorage(size: descriptor.size, zeroed: true)
        buffers[id] = Buffer(descriptor: descriptor, native: storage)
    }

    func acquireBufferStorage(size requested: UInt64, zeroed: Bool) throws -> VulkanHostBuffer {
        let size = max(4, (requested + 3) & ~3)
        if let reused = idleResourceBuffers[size]?.popLast() {
            if idleResourceBuffers[size]?.isEmpty == true { idleResourceBuffers[size] = nil }
            idleResourceBufferBytes -= reused.allocationSize
            idleResourceBufferCount -= 1
            if zeroed { reused.mapped.initializeMemory(as: UInt8.self, repeating: 0, count: Int(size)) }
            return reused
        }
        do {
            return try native.makeHostBuffer(size: size, zeroed: zeroed)
        } catch GPUError.outOfMemory where idleResourceBufferCount > 0 {
            releaseIdleResourceBuffers()
            return try native.makeHostBuffer(size: size, zeroed: zeroed)
        }
    }

    public func allocatePlanarExternalTexture(id: ResourceID, descriptor: PlanarExternalTextureDescriptor) throws {
        try requireActive()
        guard externalTextures[id] == nil, descriptor.planes.count == descriptor.format.planeComponents.count else {
            throw GPUError.validation("Invalid Vulkan external texture descriptor")
        }
        var first: (width: UInt32, height: UInt32)?
        for (index, plane) in descriptor.planes.enumerated() {
            let view = textureViews[plane]
            guard plane.device == id.device, let texture = textures[view?.texture ?? plane] else {
                throw GPUError.validation("Unknown Vulkan external texture plane")
            }
            let resource = view.map { TextureViewResource(texture: $0.texture, levels: $0.levels, aspect: $0.aspect, layers: $0.layers, dimension: $0.dimension) }
            let extent = try descriptor.planeExtent(at: index, texture: texture.descriptor, view: resource, capabilities: capabilities)
            if index == 0 { first = extent }
        }
        guard let first else { throw GPUError.validation("External texture requires a first plane") }
        let words = try descriptor.parameterWords(planeWidth: first.width, planeHeight: first.height)
        let buffer = try native.makeHostBuffer(size: UInt64(max(ComputeShaderArtifact.ExternalTextureLayout.parameterByteSize, words.count * 4)))
        words.withUnsafeBytes { buffer.mapped.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        externalTextures[id] = ExternalTextureState(planes: descriptor.planes, parameters: buffer)
    }

    public func destroyExternalTexture(id: ResourceID) {
        if !quarantine.isEmpty { deferredDestruction.append { $0.destroyExternalTexture(id: id) }; return }
        if let external = externalTextures.removeValue(forKey: id) { native.destroy(external.parameters) }
    }

    public func destroyBuffer(id: ResourceID) {
        if !quarantine.isEmpty { deferredDestruction.append { $0.destroyBuffer(id: id) }; return }
        guard let buffer = buffers.removeValue(forKey: id) else { return }
        invalidateDispatchRecording(using: id)
        if pendingDispatchRecording?.resources.contains(id) == true {
            pendingDispatchRecording?.retiredBuffers.append(buffer.native)
        } else {
            recycleBufferStorage(buffer.native)
        }
    }

    func recycleBufferStorage(_ buffer: VulkanHostBuffer) {
        if !terminal, buffer.allocationSize <= Self.idleResourceBufferByteLimit - idleResourceBufferBytes,
           idleResourceBufferCount < Self.idleResourceBufferCountLimit {
            idleResourceBuffers[buffer.size, default: []].append(buffer)
            idleResourceBufferBytes += buffer.allocationSize
            idleResourceBufferCount += 1
        } else {
            native.destroy(buffer)
        }
    }

    @discardableResult
    func releaseIdleResourceBuffers() -> Bool {
        guard idleResourceBufferCount > 0 else { return false }
        for buffers in idleResourceBuffers.values { buffers.forEach { native.destroy($0) } }
        idleResourceBuffers.removeAll()
        idleResourceBufferBytes = 0
        idleResourceBufferCount = 0
        return true
    }

    func destroyHelper(_ pipeline: Pipeline?) {
        guard let pipeline else { return }
        let f = native.f
        f.destroyPipeline(native.device, pipeline.pipeline, nil)
        f.destroyPipelineLayout(native.device, pipeline.layout, nil)
        pipeline.setLayouts.forEach { f.destroyDescriptorSetLayout(native.device, $0, nil) }
        f.destroyShaderModule(native.device, pipeline.module, nil)
    }

    public func close(owner: UInt64) {
        if !quarantine.isEmpty { deferredDestruction.append { $0.close(owner: owner) }; return }
        discardIdleDispatchRecording()
        pendingDispatchRecording?.invalidated = true
        idleCommandPools.forEach { native.f.destroyCommandPool(native.device, $0.pool, nil) }
        idleFences.forEach { native.f.destroyFence(native.device, $0, nil) }
        idleCommandPools = []
        idleFences = []
        (idleStaging + idleReadback).forEach { native.destroy($0) }
        idleStaging = []
        idleReadback = []
        destroyHelper(cachedValidator)
        destroyHelper(cachedIndexSanitizer)
        cachedIndexSanitizer = nil
        destroyHelper(multiDrawValidator)
        multiDrawValidator = nil
        for id in accelerationStructures.keys where id.device == owner { destroyAccelerationStructureNow(id: id) }
        destroyHelper(cachedDrawValidator)
        cachedValidator = nil
        cachedDrawValidator = nil
        closePresenters()
        for id in buffers.keys where id.device == owner { destroyBuffer(id: id) }
        releaseIdleResourceBuffers()
        for id in pipelines.keys where id.device == owner { destroyComputePipeline(id: id) }
        for id in renderPipelines.keys where id.device == owner { destroyRenderPipelineNow(id: id) }
        for id in textures.keys where id.device == owner { destroyTextureNow(id: id) }
        for id in samplers.keys where id.device == owner { destroySamplerNow(id: id) }
        for id in externalTextures.keys where id.device == owner { destroyExternalTexture(id: id) }
        for id in querySets.keys where id.device == owner { destroyQuerySetNow(id: id) }
    }

    // MARK: Compute pipelines

    public func allocateComputePipeline(_ pipeline: ComputePipeline, shader: ComputeShaderArtifact) throws {
        try requireActive()
        guard case .spirv(let words) = shader.artifact, !words.isEmpty else {
            throw GPUError.validation("Vulkan requires a compiled SPIR-V compute shader")
        }
        let reflected = try ComputePipeline(id: pipeline.id, shader: shader, nonFilteringSamplers: pipeline.nonFilteringSamplers)
        guard pipeline == reflected else {
            throw GPUError.validation("Vulkan compute pipeline layout does not match compiled shader")
        }
        guard pipelines[pipeline.id] == nil else { throw GPUError.validation("Duplicate Vulkan compute pipeline") }
        guard pipeline.accelerationStructureBindings.isEmpty || native.ray != nil else {
            throw GPUError.unsupported("Vulkan compute pipelines need ray query support for acceleration structures")
        }
        pipelines[pipeline.id] = try makePipeline(pipeline, words: words, entryPoint: shader.entryPoint)
    }

    func makePipeline(_ pipeline: ComputePipeline, words: [UInt32], entryPoint: String) throws -> Pipeline {
        guard pipeline.immediateByteSize <= UInt64(capabilities.maxImmediateSize) else {
            throw GPUError.validation("Immediate data exceeds the Vulkan push constant limit")
        }
        var types: [ComputeBindingSlot: UInt32] = [:]
        for binding in pipeline.bufferBindings {
            guard binding.slot.group < min(native.limits.maxBoundDescriptorSets, ComputeShaderArtifact.portableBindGroupCount) else {
                throw GPUError.validation("Bind group exceeds the Vulkan device limit")
            }
            types[binding.slot] = binding.usage == .uniform ? VK.DescriptorType.uniformBuffer : VK.DescriptorType.storageBuffer
        }
        types.merge(try vulkanHandleDescriptorTypes(sampled: pipeline.textureBindings, storage: pipeline.storageTextureBindings, samplers: pipeline.samplerBindings)) { first, _ in first }
        types.merge(vulkanExternalDescriptorTypes(pipeline.externalTextureBindings)) { first, _ in first }
        for slot in pipeline.accelerationStructureBindings { types[slot] = Self.accelerationDescriptorType }
        let setCount = (types.keys.map(\.group).max()).map { Int($0) + 1 } ?? 0
        let f = native.f
        let device = native.device

        var module: UInt64 = 0
        var layouts: [UInt64] = []
        var pipelineLayout: UInt64 = 0
        var handle: UInt64 = 0
        func cleanup() {
            if handle != 0 { f.destroyPipeline(device, handle, nil) }
            if pipelineLayout != 0 { f.destroyPipelineLayout(device, pipelineLayout, nil) }
            layouts.forEach { f.destroyDescriptorSetLayout(device, $0, nil) }
            if module != 0 { f.destroyShaderModule(device, module, nil) }
        }
        do {
            try words.withUnsafeBufferPointer { code in
                var info = VkShaderModuleCreateInfo()
                info.codeSize = code.count * 4
                info.pCode = code.baseAddress
                try vulkanCheck(withUnsafePointer(to: &info) { f.createShaderModule(device, UnsafeRawPointer($0), nil, &module) },
                                "shader module creation")
            }
            for group in 0..<setCount {
                let bindings = vulkanLayoutBindings(types: types, group: group, stages: VK.shaderStageCompute)
                var layout: UInt64 = 0
                try bindings.withUnsafeBufferPointer { pointer in
                    var info = VkDescriptorSetLayoutCreateInfo()
                    info.bindingCount = UInt32(pointer.count)
                    info.pBindings = pointer.baseAddress
                    try vulkanCheck(withUnsafePointer(to: &info) {
                        f.createDescriptorSetLayout(device, UnsafeRawPointer($0), nil, &layout)
                    }, "descriptor set layout creation")
                }
                layouts.append(layout)
            }
            var pushRange = VkPushConstantRange(size: UInt32(pipeline.immediateByteSize))
            try layouts.withUnsafeBufferPointer { pointer in
                var info = VkPipelineLayoutCreateInfo()
                info.setLayoutCount = UInt32(pointer.count)
                info.pSetLayouts = pointer.baseAddress
                try withUnsafePointer(to: &pushRange) { range in
                    if range.pointee.size > 0 {
                        info.pushConstantRangeCount = 1
                        info.pPushConstantRanges = UnsafeRawPointer(range)
                    }
                    try vulkanCheck(withUnsafePointer(to: &info) {
                        f.createPipelineLayout(device, UnsafeRawPointer($0), nil, &pipelineLayout)
                    }, "pipeline layout creation")
                }
            }
            try entryPoint.withCString { name in
                var info = VkComputePipelineCreateInfo()
                info.stage.module = module
                info.stage.pName = name
                info.layout = pipelineLayout
                try vulkanCheck(withUnsafePointer(to: &info) {
                    f.createComputePipelines(device, 0, 1, UnsafeRawPointer($0), nil, &handle)
                }, "compute pipeline creation")
            }
        } catch {
            cleanup()
            throw error
        }
        let created = Pipeline(model: pipeline, module: module, setLayouts: layouts, layout: pipelineLayout,
                               pipeline: handle, descriptorTypes: types)
        created.bufferBindings = pipeline.bufferBindings.map { ($0.slot, $0.usage) }
        created.sampledTextureSlots = pipeline.textureBindings.map(\.slot)
        created.storageTextureSlots = pipeline.storageTextureBindings.map(\.slot)
        created.samplerSlots = pipeline.samplerBindings.map(\.slot)
        created.externalSlots = pipeline.externalTextureBindings
        created.accelerationSlots = pipeline.accelerationStructureBindings
        created.hasNoBindings = created.bufferBindings.isEmpty && created.sampledTextureSlots.isEmpty
            && created.storageTextureSlots.isEmpty && created.samplerSlots.isEmpty && created.externalSlots.isEmpty
            && created.accelerationSlots.isEmpty
        return created
    }

    public func destroyComputePipeline(id: ResourceID) {
        if !quarantine.isEmpty { deferredDestruction.append { $0.destroyComputePipeline(id: id) }; return }
        guard let pipeline = pipelines.removeValue(forKey: id) else { return }
        invalidateDispatchRecording(using: id)
        if pendingDispatchRecording?.resources.contains(id) == true {
            pendingDispatchRecording?.retiredPipelines.append(pipeline)
        } else {
            destroyHelper(pipeline)
        }
    }

    // MARK: Queue

    public func submit(_ submission: Submission) async throws {
        _ = try await submitCommands(submission, commands: [])
    }

    enum Operation {
        case upload(destination: UInt64, offset: UInt64, stagingOffset: UInt64, count: UInt64)
        case copy(source: UInt64, sourceOffset: UInt64, destination: UInt64, destinationOffset: UInt64, count: UInt64)
        case fill(buffer: UInt64, offset: UInt64, count: UInt64)
        case read(source: UInt64, readbackOffset: UInt64, count: UInt64)
        case dispatch(DispatchPlan)
        case imageCopy(ImageCopyPlan)
        case textureCopy(source: UInt64, destination: UInt64, region: VkImageCopy)
        case render(RenderPlan)
        case resetQuery(pool: UInt64, index: UInt32)
        case writeTimestamp(pool: UInt64, index: UInt32, end: Bool)
        case resolveQueries(QueryResolve)
        case buildStructure(BufferCommand)
        case native(NativePlan)
    }

    struct DispatchPlan {
        var pipeline: Pipeline
        var writes: [DescriptorWrite]
        var groups: DispatchWorkgroups
        var immediates: [UInt32]
        /// GPU-authored counts: source buffer, byte offset, and the scratch slot that holds validated counts.
        var indirect: (source: UInt64, offset: UInt64, slot: Int)?
    }

    struct DescriptorWrite: Hashable {
        var set: Int
        var binding: UInt32
        var type: UInt32
        var buffer: UInt64
        var offset: UInt64
        var range: UInt64
        var image: UInt64 = 0
        var imageFormat: UInt32 = 0
        var imageAspect: UInt32 = VK.Image.aspectColor
        var baseMip: UInt32 = 0
        var viewType: UInt32 = VK.Image.viewType2D
        var baseLayer: UInt32 = 0
        var layerCount: UInt32 = 1
        var mipLevels: UInt32 = 1
        var sampler: UInt64 = 0
        var arrayElement: UInt32 = 0
        var accelerationStructure: UInt64 = 0
    }

    /// Native objects of one submitted batch. They are released only after the GPU retires the fence.
    struct PendingBatch {
        var staging: VulkanHostBuffer?
        var readback: VulkanHostBuffer?
        var scratch: VulkanHostBuffer?
        /// Host buffers of acceleration structure builds, released with the batch.
        var owned: [VulkanHostBuffer] = []
        // TLAS inputs and scratch are short-lived and usually the same size every frame.
        var topLevelBuffers: [VulkanHostBuffer] = []
        var views: [ImageViewKey: UInt64] = [:]
        var descriptorSets: [DescriptorSetKey: [UInt64]] = [:]
        var renderPasses: [UInt64] = []
        var framebuffers: [UInt64] = []
        var commandPool: UInt64 = 0
        var commandBuffer: UInt = 0
        var descriptorPool: UInt64 = 0
        var fence: UInt64 = 0
        var lostDuringQueueSubmit = false
        #if DEBUG
        var graphicsPipelineBindCount = 0
        #endif
    }

    public func submitCommands(_ submission: Submission, commands: [BufferCommand]) async throws -> [[UInt32]] {
        try await submitCommandList(submission, list: CommandList(commands))
    }

    public func submitCommandList(_ submission: Submission, list: CommandList) async throws -> [[UInt32]] {
        try await runCommandList(submission, list: list, onSubmitted: nil)
    }

    public func submitCommandList(
        _ submission: Submission, list: CommandList, onSubmitted: @escaping @Sendable () -> Void
    ) async throws -> [[UInt32]] {
        try await runCommandList(submission, list: list, onSubmitted: onSubmitted)
    }

    private func runCommandList(
        _ submission: Submission, list: CommandList, onSubmitted: (@Sendable () -> Void)?
    ) async throws -> [[UInt32]] {
        try requireActive()
        while onSubmitted != nil && submissions.isFull {
            await withCheckedContinuation { submissionWaiters.append($0) }
            try requireActive()
        }
        if submission.commandsValidated, try writeMappedBufferUploads(list) {
            onSubmitted?()
            return []
        }
        if submission.commandsValidated, pendingDispatchRecording == nil,
           let recording = idleDispatchRecording, recording.matches(list) {
            idleDispatchRecording = nil
            pendingDispatchRecording = .init(resources: recording.resources)
            try await replayDispatchRecording(recording)
            onSubmitted?()
            return []
        }
        let recordForReuse = submission.commandsValidated && pendingDispatchRecording == nil
            && list.records.count > 1 && list.records.allSatisfy { $0.kind == .dispatch }

        let owner = submission.resources.first?.device ?? list.firstPipelineDevice ??
            list.legacyCommands.lazy.compactMap { $0.recordedPass.command.computeDispatch?.pipeline.id.device }.first ?? 0
        // The device already validated a trusted submission against the same pinned resources. The lookup tables
        // below are only needed when the backend is driven directly, so they are not built (and not O(resources)) otherwise.
        let revalidate = !submission.commandsValidated
        let descriptors = revalidate ? buffers.mapValues(\.descriptor) : [:]
        let pinned = revalidate ? Set(submission.resources) : []
        let textureDescriptors = revalidate ? textures.mapValues(\.descriptor) : [:]
        let samplerDescriptors = revalidate ? samplers.mapValues { $0.descriptor } : [:]
        let viewDescriptors = revalidate ? textureViews.mapValues { TextureViewResource(texture: $0.texture, levels: $0.levels, aspect: $0.aspect, layers: $0.layers, dimension: $0.dimension) } : [:]
        let querySetDescriptors = revalidate ? querySets.mapValues { $0.descriptor } : [:]
        let externalIDs = revalidate ? Set(externalTextures.keys) : []
        let externalPlanes = revalidate ? externalTextures.mapValues(\.planes) : [:]
        let structureDescriptors = revalidate ? accelerationStructures.mapValues(\.descriptor) : [:]
        for id in submission.resources
        where buffers[id] == nil && pipelines[id] == nil && textures[id] == nil && renderPipelines[id] == nil && samplers[id] == nil && textureViews[id] == nil && querySets[id] == nil && externalTextures[id] == nil && accelerationStructures[id] == nil {
            throw GPUError.validation("Unknown Vulkan resource")
        }

        var operations: [Operation] = []
        var staged: [UInt8] = []
        /// Compact writes: the upload operation to patch and the words to copy into the staging buffer.
        var deferredWrites: [(operation: Int, words: [UInt32])] = []
        var readSizes: [UInt64] = []
        var readbackSize: UInt64 = 0
        var descriptorTotals = DescriptorTotals()
        var indirectLimits: [(linear: UInt32, axis: UInt32)] = []

        var nextRecord = 0
        func planLegacy(_ recorded: BufferCommand) throws {
            if revalidate { guard recorded.resources.allSatisfy(pinned.contains) else {
                throw GPUError.validation("Unpinned command resource")
            } }
            if revalidate { try recorded.validate(device: owner, descriptors: descriptors, textures: textureDescriptors,
                                  samplerDescriptors: samplerDescriptors, textureViews: viewDescriptors,
                                  maximumViewportDimension: capabilities.maxTextureDimension2D,
                                  maxVertexBuffers: capabilities.maxVertexBuffers,
                                  maxBindGroupsPlusVertexBuffers: capabilities.maxBindGroupsPlusVertexBuffers,
                                  querySets: querySetDescriptors,
                                  maxMultiviewViewCount: capabilities.maxMultiviewViewCount,
                                  features: capabilities.features, externalTextures: externalIDs,
                                  externalPlanes: externalPlanes,
                                  accelerationStructures: structureDescriptors,
                                  maxComputeWorkgroupsPerDimension: capabilities.maxComputeWorkgroupsPerDimension) }
            let (command, timestamps, occlusion): (BufferCommand, PassTimestampWrites?, PassOcclusionQuery?) =
                recorded.skipsAccelerationTracking ? (recorded, nil, nil) : recorded.recordedPass
            let measurement = timestamps == nil && occlusion == nil ? nil
                : try planMeasurement(timestamps: timestamps, occlusion: occlusion)
            let operationsBefore = operations.count
            defer {
                if let measurement, operations.count == operationsBefore + 1 {
                    var pass = operations[operationsBefore]
                    if case .render(var plan) = pass {
                        plan.occlusion = measurement.occlusion
                        pass = .render(plan)
                    }
                    var wrapped = measurement.measured.resets.map { Operation.resetQuery(pool: $0.pool, index: $0.index) }
                    if let begin = measurement.measured.begin { wrapped.append(.writeTimestamp(pool: begin.pool, index: begin.index, end: false)) }
                    wrapped.append(pass)
                    if let end = measurement.measured.end { wrapped.append(.writeTimestamp(pool: end.pool, index: end.index, end: true)) }
                    operations.replaceSubrange(operationsBefore..., with: wrapped)
                }
            }
            switch command {
            case .native(let pass):
                operations.append(.native(try planNative(pass)))
            case .resolveQuerySet(let set, let first, let count, let destination, let offset):
                operations.append(.resolveQueries(try planResolve(querySet: set, first: first, count: count,
                                                                  destination: destination, offset: offset)))
            case .write(let id, let offset, let words):
                let count = UInt64(words.count) * 4
                guard count > 0 else { return }
                let stagingOffset = UInt64(staged.count)
                // Little-endian hosts only, like every other raw read in this backend.
                words.withUnsafeBytes { staged.append(contentsOf: $0) }
                operations.append(.upload(destination: try handle(id), offset: offset, stagingOffset: stagingOffset, count: count))
            case .writeBytes(let id, let offset, let bytes, let dataOffset, let byteCount):
                let slice = try BufferCommand.uploadBytes(bytes, dataOffset: dataOffset, byteCount: byteCount)
                guard !slice.isEmpty else { return }
                while staged.count % 4 != 0 { staged.append(0) }
                let stagingOffset = UInt64(staged.count)
                staged.append(contentsOf: slice)
                operations.append(.upload(destination: try handle(id), offset: offset, stagingOffset: stagingOffset,
                                          count: UInt64(slice.count)))
            case .copy(let source, let sourceOffset, let destination, let destinationOffset, let byteCount):
                guard let sourceBuffer = buffers[source] else { throw GPUError.validation("Unknown Vulkan buffer") }
                let count = byteCount ?? (sourceBuffer.descriptor.size - sourceOffset)
                guard count > 0 else { return }
                operations.append(.copy(source: sourceBuffer.native.handle, sourceOffset: sourceOffset,
                                        destination: try handle(destination), destinationOffset: destinationOffset, count: count))
            case .clearBuffer(let id, let offset, let byteCount):
                guard let buffer = buffers[id] else { throw GPUError.validation("Unknown Vulkan buffer") }
                let count = byteCount ?? (buffer.descriptor.size - offset)
                guard count > 0 else { return }
                operations.append(.fill(buffer: buffer.native.handle, offset: offset, count: count))
            case .read(let id, let byteCount):
                readSizes.append(byteCount)
                operations.append(.read(source: try handle(id), readbackOffset: readbackSize, count: byteCount))
                readbackSize += (byteCount + 3) & ~3
            case .render:
                let plan = try planRender(command, totals: &descriptorTotals)
                descriptorTotals.sets += UInt32(plan.pipeline.setLayouts.count)
                operations.append(.render(plan))
            case .drawMesh:
                let plan = try planMeshDraw(command, slot: indirectLimits.count, totals: &descriptorTotals)
                descriptorTotals.sets += UInt32(plan.pipeline.setLayouts.count)
                if plan.indirect != nil {
                    // GPU-authored group counts go through the dispatch validator before the draw.
                    if cachedValidator == nil { cachedValidator = try dispatchValidatorPipeline() }
                    descriptorTotals.sets += 1
                    descriptorTotals.add(VK.DescriptorType.storageBuffer, 3)
                    indirectLimits.append(plan.meshUsesTask
                        ? (capabilities.maxTaskWorkgroupTotalCount, capabilities.maxTaskWorkgroupsPerDimension)
                        : (capabilities.maxMeshWorkgroupTotalCount, capabilities.maxMeshWorkgroupsPerDimension))
                }
                operations.append(.render(plan))
            case .renderIndexed:
                var plan = try planIndexedRender(command, totals: &descriptorTotals)
                descriptorTotals.sets += UInt32(plan.pipeline.setLayouts.count)
                // Only trusted, adjacent draws can share a plan. The device has
                // already checked each geometry range and pinned its buffers.
                if !revalidate, measurement == nil, plan.canLoadSharedPass {
                    while nextRecord < list.records.count, list.records[nextRecord].followsIndexedDraw {
                        let next = list.records[nextRecord]
                        plan.following.append(try planIndexedGeometry(list.legacy[Int(next.index)]))
                        nextRecord += 1
                    }
                }
                operations.append(.render(plan))
            case .renderMultiIndirect(let draw, let count):
                var plan = try planIndirectRender(draw, slot: 0, totals: &descriptorTotals)
                guard count.maximum <= 65_535 else { throw GPUError.unsupported("Vulkan multi-draw commands run at most 65535 draws") }
                var countBuffer: (buffer: UInt64, offset: UInt64)?
                if case .fromBuffer(let id, let offset, _) = count {
                    guard let source = buffers[id] else { throw GPUError.validation("Unknown Vulkan multi-draw count buffer") }
                    countBuffer = (source.native.handle, offset)
                }
                plan.multi = (count, plan.indexed == nil ? 16 : 20, countBuffer)
                multiDrawValidator = try multiDrawValidator ?? multiDrawValidatorPipeline()
                descriptorTotals.sets += UInt32(plan.pipeline.setLayouts.count) + 1
                descriptorTotals.add(VK.DescriptorType.storageBuffer, 3)
                operations.append(.render(plan))
            case .renderIndirect:
                let plan = try planIndirectRender(command, slot: indirectLimits.count, totals: &descriptorTotals)
                if cachedDrawValidator == nil { cachedDrawValidator = try drawValidatorPipeline() }
                descriptorTotals.sets += UInt32(plan.pipeline.setLayouts.count) + 1
                descriptorTotals.add(VK.DescriptorType.storageBuffer, 3)
                indirectLimits.append((plan.indexed == nil ? 3 : 4, 0))
                operations.append(.render(plan))
            case .copyTextureToTexture(let source, let destination, let region, let origin):
                guard !region.isEmpty else { return }
                operations.append(try planTextureCopy(source: source, destination: destination, region: region, origin: origin))
            case .copyTextureToBuffer, .copyTextureRegionToBuffer, .copyBufferToTexture, .writeTexture:
                guard let plan = try planImageCopy(command, staged: &staged) else {
                    throw GPUError.unsupported("Vulkan does not implement this command yet")
                }
                operations.append(.imageCopy(plan))
            case .buildAccelerationStructure, .buildBoxAccelerationStructure, .buildTopLevelAccelerationStructure:
                guard native.ray != nil else { throw GPUError.unsupported("This Vulkan device does not support ray queries") }
                if case .buildAccelerationStructure(_, let geometry) = command, geometry.indexBuffer != nil {
                    // The index sanitizer binds one set of three storage buffers.
                    descriptorTotals.sets += 1
                    descriptorTotals.add(VK.DescriptorType.storageBuffer, 3)
                }
                operations.append(.buildStructure(command))
            case .dispatchCompute, .dispatchComputeRanges, .dispatchComputeIndirect:
                guard let dispatch = command.computeDispatch,
                      let pipeline = pipelines[dispatch.pipeline.id], pipeline.model == dispatch.pipeline else {
                    throw GPUError.validation("Unknown Vulkan compute pipeline")
                }
                guard UInt64(dispatch.immediates.count) * 4 == (pipeline.model.immediateByteSize + 3) / 4 * 4 else {
                    throw GPUError.validation("Immediate data size does not match the compute pipeline")
                }
                let writes = pipeline.hasNoBindings ? [] : try planBindings(
                    types: pipeline.descriptorTypes,
                    buffers: pipeline.bufferBindings, suppliedBuffers: dispatch.bindings,
                    sampledTextures: pipeline.sampledTextureSlots,
                    storageTextures: pipeline.storageTextureSlots,
                    samplerSlots: pipeline.samplerSlots,
                    textureResources: dispatch.textures, samplerResources: dispatch.samplers,
                    externalSlots: pipeline.externalSlots,
                    accelerationSlots: pipeline.accelerationSlots,
                    accelerationResources: dispatch.accelerationStructures, totals: &descriptorTotals)
                descriptorTotals.sets += UInt32(pipeline.setLayouts.count)
                switch dispatch.source {
                case .direct(let groups):
                    operations.append(.dispatch(DispatchPlan(pipeline: pipeline, writes: writes, groups: groups,
                                                             immediates: dispatch.immediates, indirect: nil)))
                case .indirect(let source, let offset):
                    if cachedValidator == nil { cachedValidator = try dispatchValidatorPipeline() }
                    descriptorTotals.sets += 1
                    descriptorTotals.add(VK.DescriptorType.storageBuffer, 3)
                    operations.append(.dispatch(DispatchPlan(
                        pipeline: pipeline, writes: writes, groups: DispatchWorkgroups(x: 0), immediates: dispatch.immediates,
                        indirect: (try handle(source), offset, indirectLimits.count))))
                    indirectLimits.append((pipeline.model.maximumLinearWorkgroupCount ?? 0,
                                           capabilities.maxComputeWorkgroupsPerDimension))
                }
            default:
                throw GPUError.unsupported("Vulkan does not implement this command yet")
            }
        }
        func planCompact(_ record: CommandList.Record) throws {
            if revalidate {
                try list.forEachResource(of: record) { id in
                    guard pinned.contains(id) else { throw GPUError.validation("Unpinned command resource") }
                }
                try list.validate(record, device: owner, descriptors: descriptors,
                                  maxComputeWorkgroupsPerDimension: capabilities.maxComputeWorkgroupsPerDimension)
            }
            switch record.kind {
            case .dispatch:
                let listed = list.pipelines[Int(record.index)]
                guard let pipeline = pipelines[listed.id], pipeline.model == listed else {
                    throw GPUError.validation("Unknown Vulkan compute pipeline")
                }
                let immediateCount = Int(record.size)
                guard UInt64(immediateCount) * 4 == (pipeline.model.immediateByteSize + 3) / 4 * 4 else {
                    throw GPUError.validation("Immediate data size does not match the compute pipeline")
                }
                let writes = pipeline.hasNoBindings ? [] : try planBufferBindings(
                    pipeline, supplied: list.bindings[Int(record.start)..<Int(record.start + record.count)],
                    totals: &descriptorTotals)
                descriptorTotals.sets += UInt32(pipeline.setLayouts.count)
                let words: [UInt32] = immediateCount == 0 ? []
                    : Array(list.immediates[Int(record.offsetA)..<Int(record.offsetA) + immediateCount])
                operations.append(.dispatch(DispatchPlan(
                    pipeline: pipeline, writes: writes, groups: DispatchWorkgroups(x: record.x, y: record.y, z: record.z),
                    immediates: words, indirect: nil)))
            case .copy:
                guard let sourceBuffer = buffers[record.a] else { throw GPUError.validation("Unknown Vulkan buffer") }
                let count = record.size == .max ? sourceBuffer.descriptor.size - record.offsetA : record.size
                guard count > 0 else { return }
                operations.append(.copy(source: sourceBuffer.native.handle, sourceOffset: record.offsetA,
                                        destination: try handle(record.b), destinationOffset: record.offsetB, count: count))
            case .write:
                let count = UInt64(record.count) * 4
                guard count > 0 else { return }
                // The staging offset is patched once every legacy upload has claimed its bytes; the words are copied
                // from the list straight into the staging buffer, without an intermediate array.
                operations.append(.upload(destination: try handle(record.a), offset: record.offsetA,
                                          stagingOffset: 0, count: count))
                deferredWrites.append((operations.count - 1, list.writes[Int(record.index)]))
            case .read:
                readSizes.append(record.size)
                operations.append(.read(source: try handle(record.a), readbackOffset: readbackSize, count: record.size))
                readbackSize += (record.size + 3) & ~3
            case .clear:
                guard let buffer = buffers[record.a] else { throw GPUError.validation("Unknown Vulkan buffer") }
                let count = record.size == .max ? buffer.descriptor.size - record.offsetA : record.size
                guard count > 0 else { return }
                operations.append(.fill(buffer: buffer.native.handle, offset: record.offsetA, count: count))
            case .legacy:
                break
            }
        }

        while nextRecord < list.records.count {
            let record = list.records[nextRecord]
            nextRecord += 1
            if record.kind == .legacy {
                try planLegacy(list.command(for: record))
            } else {
                try planCompact(record)
            }
        }
        guard !operations.isEmpty else {
            onSubmitted?()
            return []
        }

        var batch = PendingBatch()
        let f = native.f
        let device = native.device
        do {
            // Legacy staged bytes come first, then each compact write, all 4-byte aligned.
            var stagingSize = (staged.count + 3) & ~3
            let legacyBytes = stagingSize
            for write in deferredWrites {
                if case .upload(let destination, let offset, _, let count) = operations[write.operation] {
                    operations[write.operation] = .upload(destination: destination, offset: offset,
                                                          stagingOffset: UInt64(stagingSize), count: count)
                }
                stagingSize += write.words.count * 4
            }
            if stagingSize > 0 {
                let staging = try acquireHostBuffer(size: UInt64(stagingSize), readback: false)
                batch.staging = staging
                if !staged.isEmpty {
                    staged.withUnsafeBytes { staging.mapped.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                }
                var cursor = legacyBytes
                for write in deferredWrites {
                    write.words.withUnsafeBytes {
                        (staging.mapped + cursor).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                    }
                    cursor += write.words.count * 4
                }
            }
            if readbackSize > 0 { batch.readback = try acquireHostBuffer(size: readbackSize, readback: true) }
            if !indirectLimits.isEmpty {
                let scratch = try native.makeHostBuffer(size: UInt64(indirectLimits.count) * Self.scratchStride)
                batch.scratch = scratch
                for (slot, limit) in indirectLimits.enumerated() {
                    let base = scratch.mapped + slot * Int(Self.scratchStride) + 512
                    base.storeBytes(of: limit.linear, as: UInt32.self)
                    (base + 4).storeBytes(of: limit.axis, as: UInt32.self)
                }
            }

            let commandBuffer = try acquireCommandBuffer(batch: &batch)

            let sizes = descriptorTotals.counts.filter { $0.value > 0 }.map { VkDescriptorPoolSize(type: $0.key, descriptorCount: $0.value) }
            if descriptorTotals.sets > 0, !sizes.isEmpty {
                try sizes.withUnsafeBufferPointer { pointer in
                    var info = VkDescriptorPoolCreateInfo()
                    info.maxSets = descriptorTotals.sets
                    info.poolSizeCount = UInt32(pointer.count)
                    info.pPoolSizes = pointer.baseAddress
                    try vulkanCheck(withUnsafePointer(to: &info) {
                        f.createDescriptorPool(device, UnsafeRawPointer($0), nil, &batch.descriptorPool)
                    }, "descriptor pool creation")
                }
            }

            var begin = VkCommandBufferBeginInfo()
            if recordForReuse { begin.flags = 0 }
            try vulkanCheck(withUnsafePointer(to: &begin) { f.beginCommandBuffer(commandBuffer, UnsafeRawPointer($0)) }, "command recording")
            func barrier(sourceStages: UInt32 = VK.pipelineStageAllCommands, destinationStages: UInt32 = VK.pipelineStageAllCommands,
                         destinationAccess: UInt32 = VK.accessMemoryRead | VK.accessMemoryWrite) {
                var memory = VkMemoryBarrier()
                memory.srcAccessMask = VK.accessMemoryWrite
                memory.dstAccessMask = destinationAccess
                withUnsafePointer(to: &memory) {
                    f.cmdPipelineBarrier(commandBuffer, sourceStages, destinationStages, 0, 1, UnsafeRawPointer($0), 0, nil, 0, nil)
                }
            }
            func copy(_ source: UInt64, _ sourceOffset: UInt64, _ destination: UInt64, _ destinationOffset: UInt64, _ count: UInt64) {
                var region = VkBufferCopy(srcOffset: sourceOffset, dstOffset: destinationOffset, size: count)
                f.cmdCopyBuffer(commandBuffer, source, destination, 1, &region)
            }
            var lastComputePipeline: UInt64 = 0
            var openRenderPass: RenderPlan?
            for operation in operations {
                if let previous = openRenderPass {
                    if case .render(let plan) = operation, plan.continuesRenderPass(previous) {
                        try recordRenderDraw(plan, following: previous, commandBuffer: commandBuffer, batch: &batch)
                        openRenderPass = plan
                        continue
                    }
                    native.g.cmdEndRenderPass(commandBuffer)
                    barrier()
                    openRenderPass = nil
                }
                if case .dispatch = operation {} else { lastComputePipeline = 0 }
                switch operation {
                case .upload(let destination, let offset, let stagingOffset, let count):
                    copy(batch.staging!.handle, stagingOffset, destination, offset, count)
                case .copy(let source, let sourceOffset, let destination, let destinationOffset, let count):
                    copy(source, sourceOffset, destination, destinationOffset, count)
                case .fill(let buffer, let offset, let count):
                    f.cmdFillBuffer(commandBuffer, buffer, offset, count, 0)
                case .read(let source, let readbackOffset, let count):
                    copy(source, 0, batch.readback!.handle, readbackOffset, count)
                case .imageCopy(let plan):
                    let bufferHandle: UInt64
                    switch plan.buffer {
                    case .staging: bufferHandle = batch.staging!.handle
                    case .handle(let handle): bufferHandle = handle
                    }
                    var region = plan.region
                    if plan.toImage {
                        native.g.cmdCopyBufferToImage(commandBuffer, bufferHandle, plan.image, VK.Image.layoutGeneral, 1, &region)
                    } else {
                        native.g.cmdCopyImageToBuffer(commandBuffer, plan.image, VK.Image.layoutGeneral, bufferHandle, 1, &region)
                    }
                case .textureCopy(let source, let destination, var region):
                    native.g.cmdCopyImage(commandBuffer, source, VK.Image.layoutGeneral,
                                          destination, VK.Image.layoutGeneral, 1, &region)
                case .resetQuery(let pool, let index):
                    native.g.cmdResetQueryPool(commandBuffer, pool, index, 1)
                case .writeTimestamp(let pool, let index, let end):
                    native.g.cmdWriteTimestamp(commandBuffer, end ? VulkanQuery.bottomOfPipe : VulkanQuery.topOfPipe, pool, index)
                case .buildStructure(let command):
                    try recordStructureBuild(command, commandBuffer: commandBuffer, batch: &batch, barrier: { barrier() })
                case .native(let plan):
                    // Earlier commands are visible to the pass, and its writes to the commands after it.
                    barrier()
                    try recordNative(plan, commandBuffer: commandBuffer, batch: &batch)
                    barrier()
                case .resolveQueries(let resolve):
                    f.cmdFillBuffer(commandBuffer, resolve.destination, resolve.destinationOffset, UInt64(resolve.count) * 8, 0)
                    barrier()
                    for index in resolve.written {
                        native.g.cmdCopyQueryPoolResults(
                            commandBuffer, resolve.pool, index, 1, resolve.destination,
                            resolve.destinationOffset + UInt64(index - resolve.first) * 8, 8, VulkanQuery.results64Bit)
                    }
                case .render(var plan):
                    if !revalidate, plan.canShareRenderPass {
                        try beginRenderPass(plan, commandBuffer: commandBuffer, batch: &batch)
                        try recordRenderDraw(plan, commandBuffer: commandBuffer, batch: &batch)
                        openRenderPass = plan
                        continue
                    }
                    if let multi = plan.multi, let indirect = plan.indirect, let validator = multiDrawValidator {
                        // Validate every argument record into a private copy, then draw from the copy.
                        let draws = UInt64(multi.count.maximum)
                        let bytes = draws * multi.stride
                        let validatedOffset = (bytes + 255) & ~255
                        let arguments = try native.makeHostBuffer(size: validatedOffset + bytes)
                        let parameters = try native.makeHostBuffer(size: 16)
                        batch.owned += [arguments, parameters]
                        parameters.mapped.storeBytes(of: UInt32(multi.stride / 4), as: UInt32.self)
                        (parameters.mapped + 4).storeBytes(of: UInt32(plan.indexed == nil ? 3 : 4), as: UInt32.self)
                        (parameters.mapped + 8).storeBytes(of: UInt32(draws), as: UInt32.self)
                        copy(indirect.source, indirect.offset, arguments.handle, 0, bytes)
                        barrier()
                        try bindDescriptors(commandBuffer: commandBuffer, bindPoint: VK.pipelineBindPointCompute,
                                            layout: validator.layout, setLayouts: validator.setLayouts, writes: [
                            .init(set: 0, binding: 0, type: VK.DescriptorType.storageBuffer, buffer: arguments.handle, offset: 0, range: bytes),
                            .init(set: 0, binding: 1, type: VK.DescriptorType.storageBuffer, buffer: arguments.handle, offset: validatedOffset, range: bytes),
                            .init(set: 0, binding: 2, type: VK.DescriptorType.storageBuffer, buffer: parameters.handle, offset: 0, range: 16),
                        ], batch: &batch)
                        f.cmdBindPipeline(commandBuffer, VK.pipelineBindPointCompute, validator.pipeline)
                        f.cmdDispatch(commandBuffer, UInt32(draws), 1, 1)
                        barrier()
                        plan.indirectArguments = (arguments.handle, validatedOffset)
                    } else
                    if let indirect = plan.indirect, plan.meshGroups != nil, let validator = cachedValidator, let scratch = batch.scratch {
                        let base = UInt64(indirect.slot) * Self.scratchStride
                        copy(indirect.source, indirect.offset, scratch.handle, base, 12)
                        barrier()
                        try bindDescriptors(commandBuffer: commandBuffer, bindPoint: VK.pipelineBindPointCompute,
                                            layout: validator.layout, setLayouts: validator.setLayouts, writes: [
                            .init(set: 0, binding: 0, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base, range: 12),
                            .init(set: 0, binding: 1, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 256, range: 12),
                            .init(set: 0, binding: 2, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 512, range: 8),
                        ], batch: &batch)
                        f.cmdBindPipeline(commandBuffer, VK.pipelineBindPointCompute, validator.pipeline)
                        f.cmdDispatch(commandBuffer, 1, 1, 1)
                        barrier()
                        plan.indirectArguments = (scratch.handle, base + 256)
                    } else if let indirect = plan.indirect, let drawValidator = cachedDrawValidator, let scratch = batch.scratch {
                        let base = UInt64(indirect.slot) * Self.scratchStride
                        copy(indirect.source, indirect.offset, scratch.handle, base, plan.indexed == nil ? 16 : 20)
                        barrier()
                        try bindDescriptors(commandBuffer: commandBuffer, bindPoint: VK.pipelineBindPointCompute,
                                            layout: drawValidator.layout, setLayouts: drawValidator.setLayouts, writes: [
                            .init(set: 0, binding: 0, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base, range: 20),
                            .init(set: 0, binding: 1, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 256, range: 20),
                            .init(set: 0, binding: 2, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 512, range: 8),
                        ], batch: &batch)
                        f.cmdBindPipeline(commandBuffer, VK.pipelineBindPointCompute, drawValidator.pipeline)
                        f.cmdDispatch(commandBuffer, 1, 1, 1)
                        barrier()
                        plan.indirectArguments = (scratch.handle, base + 256)
                    }
                    try recordRender(plan, commandBuffer: commandBuffer, batch: &batch)
                case .dispatch(let plan):
                    func bind(_ pipeline: Pipeline, _ writeList: [DescriptorWrite]) throws {
                        try bindDescriptors(commandBuffer: commandBuffer, bindPoint: VK.pipelineBindPointCompute,
                                            layout: pipeline.layout, setLayouts: pipeline.setLayouts, writes: writeList,
                                            batch: &batch)
                        f.cmdBindPipeline(commandBuffer, VK.pipelineBindPointCompute, pipeline.pipeline)
                    }
                    var indirectOffset: UInt64 = 0
                    if let indirect = plan.indirect, let validator = cachedValidator, let scratch = batch.scratch {
                        let base = UInt64(indirect.slot) * Self.scratchStride
                        copy(indirect.source, indirect.offset, scratch.handle, base, 12)
                        barrier()
                        try bind(validator, [
                            .init(set: 0, binding: 0, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base, range: 12),
                            .init(set: 0, binding: 1, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 256, range: 12),
                            .init(set: 0, binding: 2, type: VK.DescriptorType.storageBuffer, buffer: scratch.handle, offset: base + 512, range: 8),
                        ])
                        f.cmdDispatch(commandBuffer, 1, 1, 1)
                        barrier()
                        indirectOffset = base + 256
                    }
                    // Repeating a resource-free dispatch of the same pipeline needs no rebind.
                    if !(plan.writes.isEmpty && plan.pipeline.setLayouts.isEmpty && plan.indirect == nil
                         && lastComputePipeline == plan.pipeline.pipeline) {
                        try bind(plan.pipeline, plan.writes)
                    }
                    lastComputePipeline = plan.indirect == nil ? plan.pipeline.pipeline : 0
                    if !plan.immediates.isEmpty {
                        plan.immediates.withUnsafeBytes {
                            f.cmdPushConstants(commandBuffer, plan.pipeline.layout, VK.shaderStageCompute, 0,
                                               UInt32($0.count), $0.baseAddress!)
                        }
                    }
                    if plan.indirect != nil, let scratch = batch.scratch {
                        f.cmdDispatchIndirect(commandBuffer, scratch.handle, indirectOffset)
                    } else {
                        f.cmdDispatch(commandBuffer, plan.groups.x, plan.groups.y, plan.groups.z)
                    }
                }
                // A dispatch without bound resources has nothing to order against later work.
                if case .dispatch(let plan) = operation, plan.writes.isEmpty, plan.indirect == nil { continue }
                barrier()
            }
            if openRenderPass != nil {
                native.g.cmdEndRenderPass(commandBuffer)
                barrier()
            }
            #if DEBUG
            lastRenderPassCount = batch.renderPasses.count
            lastImageViewCount = batch.views.count
            lastGraphicsPipelineBindCount = batch.graphicsPipelineBindCount
            lastDescriptorSetCapacity = descriptorTotals.sets
            #endif
            barrier(destinationStages: VK.pipelineStageHost, destinationAccess: VK.accessHostRead)
            try vulkanCheck(f.endCommandBuffer(commandBuffer), "command recording")

            try submitBatch(&batch)
        } catch {
            failedSubmission(batch, error: error)
            throw error
        }

        if recordForReuse {
            let resources = Set(submission.resources).union(list.pipelines.map(\.id))
            pendingDispatchRecording = .init(resources: resources)
            try await waitForBatch(batch, recording: true)
            finishDispatchRecording(.init(list: list, batch: batch, resources: resources))
            onSubmitted?()
            return []
        }
        // All resource-bearing operations finish with an all-commands memory barrier. The next
        // list may now enter the same queue. Only a signalled fence permits pool reuse or readback.
        if let onSubmitted {
            submissions.submitted(fence: batch.fence, resources: submission.resources)
            onSubmitted()
        }
        #if DEBUG
        if onSubmitted != nil { await beforeFenceWaitForTesting?() }
        #endif
        try await waitForBatch(batch, pipelined: onSubmitted != nil)
        if onSubmitted != nil { finishSubmission(fence: batch.fence) }
        var results: [[UInt32]] = []
        if let readback = batch.readback {
            for (operation, size) in zip(operations.compactMap { operation -> UInt64? in
                if case .read(_, let offset, _) = operation { return offset }
                return nil
            }, readSizes) {
                let count = Int(size / 4)
                let words = [UInt32](unsafeUninitializedCapacity: count) { buffer, initialized in
                    if count > 0 {
                        UnsafeMutableRawBufferPointer(buffer).copyMemory(
                            from: UnsafeRawBufferPointer(start: readback.mapped + Int(operation), count: count * 4))
                    }
                    initialized = count
                }
                results.append(words)
            }
        }
        releaseBatch(batch, recycle: true)
        return results
    }

    /// Vulkan makes coherent host writes visible on the next submission. Check all destinations
    /// before writing the first byte, since an earlier command may still be using a buffer.
    /// Keep uploads interleaved with other commands in the regular path, where GPU barriers enforce their order.
    private func writeMappedBufferUploads(_ list: CommandList) throws -> Bool {
        guard submissions.canMapUploads(list) else { return false }
        for command in list.legacyCommands {
            guard case .writeBytes(let id, let offset, let bytes, let dataOffset, let byteCount) = command,
                  let buffer = buffers[id] else { throw GPUError.validation("Unknown Vulkan upload buffer") }
            let source = try BufferCommand.uploadBytes(bytes, dataOffset: dataOffset, byteCount: byteCount)
            guard !source.isEmpty else { continue }
            source.withUnsafeBytes {
                (buffer.native.mapped + Int(offset)).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
        }
        return true
    }

    /// Per indirect dispatch: raw counts at 0, validated counts at 256, limits at 512.
    private static let scratchStride: UInt64 = 768

    /// Zeroes GPU-authored workgroup counts that exceed device limits, as the Metal backend does.
    private func dispatchValidatorPipeline() throws -> Pipeline {
        let shader = try IndependentShaderCompiler().compileCompute(.wgsl("""
            @group(0) @binding(0) var<storage, read> source: array<u32, 3>;
            @group(0) @binding(1) var<storage, read_write> destination: array<u32, 3>;
            @group(0) @binding(2) var<storage, read> limits: array<u32, 2>;
            @compute @workgroup_size(1)
            fn validate_dispatch() {
                let x = source[0];
                let y = source[1];
                let z = source[2];
                var invalid = x > limits[1] || y > limits[1] || z > limits[1] || x == 0u || y == 0u || z == 0u;
                if (!invalid && limits[0] != 0u) { invalid = z > limits[0] / x / y; }
                if (invalid) {
                    destination[0] = 0u; destination[1] = 0u; destination[2] = 0u;
                } else {
                    destination[0] = x; destination[1] = y; destination[2] = z;
                }
            }
            """), to: .spirv)
        guard case .spirv(let words) = shader.artifact else { throw GPUError.backendFailure("Dispatch validator is not SPIR-V") }
        let model = try ComputePipeline(id: ResourceID(device: 0, serial: 0), shader: shader)
        return try makePipeline(model, words: words, entryPoint: shader.entryPoint)
    }

    func handle(_ id: ResourceID) throws -> UInt64 {
        guard let buffer = buffers[id] else { throw GPUError.validation("Unknown Vulkan buffer") }
        return buffer.native.handle
    }

    /// Idle host buffers kept for reuse. Larger ones are destroyed on release so the pool never pins much memory.
    private static let hostPoolLimit: UInt64 = 256 << 20

    /// Rounds a request up to a pool size class: powers of two up to 4 MiB, then multiples of 4 MiB.
    private static func hostPoolClass(_ size: UInt64) -> UInt64 {
        if size <= 4 << 20 {
            var value: UInt64 = 64 << 10
            while value < size { value <<= 1 }
            return value
        }
        return (size + (4 << 20) - 1) / (4 << 20) * (4 << 20)
    }

    /// Takes the smallest idle buffer that fits, or allocates one of the request's size class. Contents are undefined.
    func acquireHostBuffer(size: UInt64, readback: Bool) throws -> VulkanHostBuffer {
        let wanted = Self.hostPoolClass(size)
        let pool = readback ? idleReadback : idleStaging
        var best: Int?
        for (index, candidate) in pool.enumerated() where candidate.size >= size && candidate.size <= wanted * 2 {
            if best == nil || candidate.size < pool[best!].size { best = index }
        }
        if let best {
            return readback ? idleReadback.remove(at: best) : idleStaging.remove(at: best)
        }
        return try native.makeHostBuffer(size: wanted, forReadback: readback, forStaging: !readback, zeroed: false)
    }

    func recycleHostBuffer(_ buffer: VulkanHostBuffer, readback: Bool) {
        let pooled = (idleStaging + idleReadback).reduce(UInt64(0)) { $0 + $1.size }
        guard pooled + buffer.size <= Self.hostPoolLimit else { native.destroy(buffer); return }
        if readback { idleReadback.append(buffer) } else { idleStaging.append(buffer) }
    }

    /// Waits for the fence on a dispatch thread, so no cooperative thread blocks and completion wakes the caller
    /// immediately (sleep-polling is limited by the OS timer tick, about 15.6 ms on Windows).
    /// Cancelling the caller does not stop the wait, because native resources must outlive the GPU work.
    func waitForFence(_ fence: UInt64, pipelined: Bool = false) async throws {
        // Short work usually finishes within microseconds. Spinning briefly avoids a thread hop and wake-up latency.
        let clock = ContinuousClock()
        let spinUntil = clock.now + .microseconds(150)
        while true {
            let status = native.f.getFenceStatus(native.device, fence)
            if status == VK.success { return }
            guard status == VK.notReady else { try vulkanCheck(status, "fence wait"); return }
            // Yield the Vulkan actor promptly so it can encode the next accepted list.
            if pipelined || clock.now >= spinUntil { break }
        }
        let wait = native.f.waitForFences
        let device = native.device
        let (seconds, attoseconds) = timeout.components
        let nanoseconds = UInt64(clamping: seconds).multipliedReportingOverflow(by: 1_000_000_000)
        let limit = nanoseconds.overflow ? UInt64.max : nanoseconds.partialValue &+ UInt64(attoseconds / 1_000_000_000)
        let status: VkResult = await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                var handle = fence
                continuation.resume(returning: wait(device, 1, &handle, 1, limit))
            }
        }
        if status == VK.success { return }
        if status == VK.timeout { throw GPUError.timeout }
        try vulkanCheck(status, "fence wait")
    }
}
