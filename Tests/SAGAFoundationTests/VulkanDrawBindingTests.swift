#if os(Windows) || os(Linux) || os(Android)
import SAGACore
import SAGATypes
@testable import SAGAVulkan
import Testing

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanDrawBindingReuseTracksEachResourceAndBufferRange() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let buffer = try await device.createBuffer(.init(size: 512, usage: [.uniform]))
        let image = TextureDescriptor(width: 4, height: 4, format: .rgba8Unorm, usage: [.textureBinding])
        let first = try await device.createTexture(image)
        let second = try await device.createTexture(image)
        let nearest = try await device.createSampler()
        let linear = try await device.createSampler(.init(minFilter: .linear, magFilter: .linear))
        try await backend.checkDrawBindings(buffer, first, second, nearest, linear)
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}

private extension VulkanDevice {
    func checkDrawBindings(_ buffer: ResourceID, _ first: ResourceID, _ second: ResourceID,
                           _ nearest: ResourceID, _ linear: ResourceID) throws {
        let uniform = ComputeBindingSlot(binding: 0)
        let texture = ComputeBindingSlot(binding: 1)
        let sampler = ComputeBindingSlot(binding: 2)
        var totals = DescriptorTotals()
        func draw(_ offset: UInt64, _ size: UInt64, _ image: ResourceID, _ filtering: ResourceID,
                  layout: UInt64 = 1, group: UInt32 = 0) throws -> [DescriptorWrite] {
            let slot = ComputeBindingSlot(group: group, binding: uniform.binding)
            return try planBindings(
                types: [slot: VK.DescriptorType.uniformBuffer, texture: VK.DescriptorType.sampledImage,
                        sampler: VK.DescriptorType.sampler],
                buffers: [(slot, .uniform)], suppliedBuffers: [:], sampledTextures: [texture], storageTextures: [],
                samplerSlots: [sampler], textureResources: [texture: image], samplerResources: [sampler: filtering],
                additionalBuffers: [slot: .init(buffer: buffer, offset: offset, size: size)],
                renderPipeline: .init(device: buffer.device, serial: layout), totals: &totals)
        }
        let base = try draw(0, 16, first, nearest)
        let repeated = try draw(0, 16, first, nearest)
        #expect(base == repeated)
        // A second draw of the same material should share the complete immutable write list.
        let reused = base.withUnsafeBufferPointer { a in
            repeated.withUnsafeBufferPointer { b in a.baseAddress == b.baseAddress }
        }
        #expect(reused)
        #expect(base.count == 3)
        let changed = try draw(256, 16, second, linear)
        #expect(changed[0].offset == 256)
        #expect(changed[1].image != base[1].image)
        #expect(changed[2].sampler != base[2].sampler)
        let shorter = try draw(256, 8, second, linear)
        #expect(shorter[0].range == 8)
        #expect(shorter[1...] == changed[1...])
        let otherLayout = try draw(256, 8, second, linear, layout: 2, group: 1)
        #expect(otherLayout[0].set == 1)
        #expect(totals.counts == [VK.DescriptorType.uniformBuffer: 5, VK.DescriptorType.sampledImage: 5,
                                  VK.DescriptorType.sampler: 5])
        #expect(throws: (any Error).self) { try draw(256, 512, second, linear, layout: 2, group: 1) }
        let anotherImage = try draw(256, 8, first, linear, layout: 2, group: 1)
        #expect(anotherImage[1].image == base[1].image)
        #expect(anotherImage[2].sampler == changed[2].sampler)
        let anotherSampler = try draw(256, 8, first, nearest, layout: 2, group: 1)
        #expect(anotherSampler[2].sampler == base[2].sampler)
        let anotherOffset = try draw(0, 8, first, nearest, layout: 2, group: 1)
        #expect(anotherOffset[0].offset == 0)
        #expect(anotherOffset[0].set == 1)
    }
}

@Test func vulkanDescriptorLookupKeepsDistinctViewsOfTheSameImage() {
    typealias Key = VulkanDevice.DescriptorSetKey
    var image = VulkanDevice.DescriptorWrite(set: 0, binding: 2, type: VK.DescriptorType.sampledImage,
                                              buffer: 0, offset: 0, range: 0, image: 17)
    let color = Key(layout: 12, writes: [image])
    image.imageAspect = VK.Depth.aspectDepth
    let depth = Key(layout: 12, writes: [image])
    let lookup = [color: 1, depth: 2]
    #expect(lookup[color] == 1)
    #expect(lookup[depth] == 2)
}
#endif
