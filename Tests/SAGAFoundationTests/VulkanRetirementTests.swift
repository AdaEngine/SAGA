#if DEBUG && (os(Windows) || os(Linux) || os(Android))
import SAGACore
import SAGATypes
import SAGACompiler
@testable import SAGAVulkan
import Testing

private actor HeldVulkanFences {
    let resume = Gate()
    private(set) var count = 0

    func hold() async {
        count += 1
        await resume.wait()
    }
}

private extension VulkanDevice {
    func injectFailure(_ error: GPUError, poll: Gate, fences: HeldVulkanFences? = nil) {
        fenceFailureForTesting = error
        beforeFencePollForTesting = { await poll.wait() }
        if let fences { beforeFenceWaitForTesting = { await fences.hold() } }
    }

    func holdFences(_ fences: HeldVulkanFences) {
        beforeFenceWaitForTesting = { await fences.hold() }
    }

    var windowHeld: Bool { submissions.isFull && !submissionWaiters.isEmpty }
    var retainedNativeResources: Bool { !buffers.isEmpty && !textures.isEmpty && !renderPipelines.isEmpty }
    var drawValidatorHandle: UInt64? { cachedDrawValidator?.pipeline }
    var hasReusableRecording: Bool { idleDispatchRecording != nil }
    var pendingReleaseCount: Int { quarantine.count }
    var drained: Bool {
        quarantine.isEmpty && deferredDestruction.isEmpty && submissionWaiters.isEmpty &&
        pendingDispatchRecording == nil && buffers.isEmpty && textures.isEmpty &&
        pipelines.isEmpty && renderPipelines.isEmpty
    }
}

private func waitUntil(_ condition: () async -> Bool) async throws -> Bool {
    let clock = ContinuousClock()
    let deadline = clock.now + .seconds(5)
    while clock.now < deadline {
        if await condition() { return true }
        try await Task.sleep(for: .milliseconds(2))
    }
    return false
}

private func constantRenderPipeline(_ device: Device) async throws -> RenderPipeline {
    let compiler = IndependentShaderCompiler()
    let source = """
        @vertex fn vs() -> @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
        @fragment fn fs() -> @location(0) vec4f { return vec4f(1, 0, 0, 1); }
        """
    let vertex = try compiler.compileRenderStage(.wgsl(source), entryPoint: "vs", to: .spirv)
    let fragment = try compiler.compileRenderStage(.wgsl(source), entryPoint: "fs", to: .spirv)
    return try await device.createRenderPipeline(vertex: vertex, fragment: fragment, colorFormat: .rgba8Unorm)
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive, .timeLimit(.minutes(1)),
      arguments: [GPUError.timeout, GPUError.outOfMemory])
func vulkanFailedWaitRetainsResourcesUntilPhysicalRetirement(error: GPUError) async throws {
    let adapter = try #require(VulkanBackend.requestAdapter())
    let backend = try VulkanDevice(adapter: adapter, timeout: .seconds(10), pipelineCommands: true)
    let device = try await Device.make(backend: backend)
    let poll = Gate()
    let fences = HeldVulkanFences()
    do {
        let target = try await device.createTexture(.init(width: 8, height: 8, format: .rgba8Unorm, usage: [.renderAttachment]))
        let pipeline = try await constantRenderPipeline(device)
        let buffer = try await device.createBuffer(.init(size: 16, usage: [.copyDestination]))
        await backend.injectFailure(error, poll: poll, fences: fences)
        var tickets: [CommandTicket] = []
        for _ in 0...VulkanSubmissionWindow.limit {
            tickets.append(try await device.submitCommands([
                .clearBuffer(buffer: buffer),
                .render(pipeline: pipeline, target: target, colorLoad: .load, vertexCount: 3),
            ]))
        }
        try await device.destroyBuffer(buffer)
        try await device.destroyTexture(target)
        #expect(try await waitUntil { await backend.windowHeld })
        await fences.resume.release()
        for ticket in tickets {
            await #expect(throws: GPUError.self) { try await ticket.wait() }
        }
        await device.close()
        #expect(await backend.pendingReleaseCount == VulkanSubmissionWindow.limit)
        #expect(await backend.retainedNativeResources)
        #expect(await backend.quarantinedReleasesForTesting == 0)
        await poll.release()
        #expect(try await waitUntil { await backend.drained })
        #expect(await backend.quarantinedReleasesForTesting == VulkanSubmissionWindow.limit)
    } catch {
        await fences.resume.release()
        await poll.release()
        await device.close()
        throw error
    }
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive, .timeLimit(.minutes(1)))
func vulkanFailedInitializationNeverPublishesAnImage() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    let poll = Gate()
    await backend.injectFailure(.timeout, poll: poll)
    await #expect(throws: GPUError.self) {
        try await device.createTexture(.init(width: 8, height: 8, format: .rgba8Unorm, usage: [.renderAttachment]))
    }
    await device.close()
    #expect(await backend.pendingReleaseCount == 1)
    await poll.release()
    #expect(try await waitUntil { await backend.drained })
    #expect(await backend.quarantinedReleasesForTesting == 1)
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive, .timeLimit(.minutes(1)))
func vulkanFailedReplayKeepsTheRecordingUntilItsFenceSignals() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    let poll = Gate()
    do {
        let shader = try IndependentShaderCompiler().compileCompute(.wgsl("@compute @workgroup_size(1) fn cs() {}"), to: .spirv)
        let pipeline = try await device.createComputePipeline(shader)
        let dispatch = BufferCommand.dispatchCompute(pipeline: pipeline, bindings: [:], workgroups: .init(x: 1))
        let list = CommandList([dispatch, dispatch])
        _ = try await device.submit(list).wait()
        #expect(await backend.hasReusableRecording)
        await backend.injectFailure(.timeout, poll: poll)
        let replay = try await device.submit(list)
        await #expect(throws: GPUError.self) { try await replay.wait() }
        await device.close()
        #expect(await backend.pendingReleaseCount == 1)
        await poll.release()
        #expect(try await waitUntil { await backend.drained })
        #expect(await backend.quarantinedReleasesForTesting == 1)
    } catch {
        await poll.release()
        await device.close()
        throw error
    }
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive, .timeLimit(.minutes(1)))
func vulkanIndirectDrawPublishesValidatorBeforeRetirement() async throws {
    let adapter = try #require(VulkanBackend.requestAdapter())
    let backend = try VulkanDevice(adapter: adapter, timeout: .seconds(10), pipelineCommands: true)
    let device = try await Device.make(backend: backend)
    let fences = HeldVulkanFences()
    do {
        let target = try await device.createTexture(.init(width: 8, height: 8, format: .rgba8Unorm, usage: [.renderAttachment]))
        let pipeline = try await constantRenderPipeline(device)
        let arguments = try await device.createBuffer(.init(size: 16, usage: [.indirect, .copyDestination]))
        await backend.holdFences(fences)
        let first = try await device.submitCommands([.clearBuffer(buffer: arguments)])
        let draw = BufferCommand.renderIndirect(pipeline: pipeline, target: target, colorLoad: .load, indirectBuffer: arguments)
        let second = try await device.submitCommands([draw])
        #expect(try await waitUntil { await fences.count == 2 })
        let handle = try #require(await backend.drawValidatorHandle)
        await fences.resume.release()
        _ = try await first.wait()
        _ = try await second.wait()
        #expect(await backend.drawValidatorHandle == handle)
        _ = try await device.submitCommands([draw]).wait()
        #expect(await backend.drawValidatorHandle == handle)
    } catch {
        await fences.resume.release()
        await device.close()
        throw error
    }
    await device.close()
}
#endif
