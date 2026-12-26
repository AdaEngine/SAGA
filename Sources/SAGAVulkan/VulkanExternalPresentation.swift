import SAGATypes

/// Synchronous external bootstrap. Pointers are borrowed only for the call.
/// Successful callbacks transfer Vulkan object destruction to SAGA and return VK_SUCCESS.
public protocol VulkanCreationProvider: Sendable {
    var apiVersion: UInt32 { get }
    func createInstance(_ getProcAddr: UnsafeRawPointer, _ info: UnsafeRawPointer, _ result: UnsafeMutablePointer<UInt>) -> Int32
    func physicalDevice(instance: UInt) throws -> UInt
    func createDevice(_ physical: UInt, _ info: UnsafeRawPointer, _ result: UnsafeMutablePointer<UInt>) -> Int32
}

extension VulkanDevice {
    /// Drain pending writes before returning external images on an error path.
    public func waitForExternalWork() throws {
        try vulkanCheck(native.f.deviceWaitIdle(native.device), "wait for external presentation")
    }

    /// Serialize external access to queue zero with submissions on this device.
    /// The callback receives the instance, physical device, logical device and queue family.
    public func withQueueAccess<T: Sendable>(
        _ body: @Sendable (UInt, UInt, UInt, UInt32) throws -> T
    ) rethrows -> T {
        try body(native.instance.handle, native.physical, native.device, native.queueFamily)
    }
}

extension VulkanNativePassContext {
    /// Copy the base level to a borrowed single-sample color attachment of the same size.
    /// The caller guarantees compatible texel blocks, transfer usage and ownership through retirement.
    /// A bitwise copy preserves encoded color values when the destination is sRGB.
    public func copyColor(_ resource: ResourceID, intoAttachment destination: UInt64) throws {
        let source = try image(resource)
        guard destination != 0, source.aspectMask == 1, source.arrayLayers == 1,
              let barrierAddress = deviceProcedure("vkCmdPipelineBarrier"),
              let copyAddress = deviceProcedure("vkCmdCopyImage") else {
            throw GPUError.validation("Invalid external Vulkan color copy")
        }
        typealias Barrier = @convention(c) (UInt, UInt32, UInt32, UInt32, UInt32, UnsafeRawPointer?, UInt32, UnsafeRawPointer?, UInt32, UnsafeRawPointer?) -> Void
        typealias Copy = @convention(c) (UInt, UInt64, UInt32, UInt64, UInt32, UInt32, UnsafeRawPointer) -> Void
        let barrier = unsafeBitCast(barrierAddress, to: Barrier.self)
        let copy = unsafeBitCast(copyAddress, to: Copy.self)
        let attachment: UInt32 = 2
        let transfer = VKPresent.layoutTransferDestination
        func transition(_ old: UInt32, _ new: UInt32) {
            var b = VkImageMemoryBarrier()
            b.image = destination
            b.oldLayout = old
            b.newLayout = new
            b.srcAccessMask = old == transfer ? VKPresent.accessTransferWrite : 0
            b.dstAccessMask = new == transfer ? VKPresent.accessTransferWrite : 0
            withUnsafePointer(to: &b) {
                barrier(commandBuffer, VK.pipelineStageAllCommands, VK.pipelineStageAllCommands, 0, 0, nil, 0, nil, 1, $0)
            }
        }
        transition(attachment, transfer)
        let layers = VkImageSubresourceLayers(aspectMask: 1, mipLevel: 0, baseArrayLayer: 0, layerCount: 1)
        var region = VkImageCopy(srcSubresource: layers, srcOffset: VkOffset3D(),
                                 dstSubresource: layers, dstOffset: VkOffset3D(),
                                 extent: VkExtent3D(width: source.width, height: source.height))
        withUnsafePointer(to: &region) { copy(commandBuffer, source.image, VK.Image.layoutGeneral, destination, transfer, 1, $0) }
        transition(transfer, attachment)
    }
}
