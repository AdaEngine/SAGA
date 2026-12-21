#if canImport(Metal) && canImport(QuartzCore)
import QuartzCore
import SAGABackend
import SAGACore
@testable import SAGAMetal
import SAGATypes
import Testing

@MainActor
@Test func metalPresentAdmitsCommandsBeforeRetirementButQueuesTheNextPresent() async throws {
    let backend = try MetalBackend.makeDevice(surface: MetalPresentationSurface(layer: CAMetalLayer()))
    let device = try await Device.make(backend: backend)
    let pending = BackendCompletion()
    let release = Gate()
    do {
        let target = try await device.createTexture(.init(width: 8, height: 8, format: .rgba8Unorm,
                                                         usage: [.renderAttachment, .copySource]))
        let buffer = try await device.createBuffer(.init(size: 4, usage: [.mapRead, .copyDestination]))
        backend.setRetirementHookForTesting {
            await pending.finish(.success(()))
            await release.wait()
        }
        let first = try await device.present(target)
        try await pending.wait(timeout: .seconds(5))
        let draw = try await device.submitCommands([.write(buffer: buffer, offset: 0, words: [3])])
        let second = try await device.present(target)
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while backend.resourceCountsForTesting().batches < 2, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        let queued = backend.resourceCountsForTesting().batches
        await release.release()
        #expect(queued == 2)
        try await first.wait()
        _ = try await draw.wait()
        try await second.wait()
        await device.close()
    } catch {
        await release.release()
        await device.close()
        throw error
    }
}
#endif
