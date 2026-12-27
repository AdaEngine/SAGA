#if canImport(Metal) && canImport(QuartzCore)
import Dispatch
import QuartzCore
import SAGABackend
import SAGACore
@testable import SAGAMetal
import SAGATypes
import Testing

#if os(macOS)
@MainActor
@Test func metalPresentLetsMainActorRemoveASurfaceWhileAcquiringADrawable() async throws {
    let layer = WaitingMetalLayer()
    let backend = try MetalBackend.makePresentableDevice()
    let surface = try backend.addSurface(MetalPresentationSurface(layer: layer))
    let device = try await Device.make(backend: backend)
    do {
        let target = try await device.createTexture(.init(width: 8, height: 8, format: .bgra8Unorm, usage: .copySource))
        let ticket = try await device.present(target, surface: surface)
        let deadline = ContinuousClock.now + .seconds(2)
        while backend.presentingSurfaces[surface] == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(backend.presentingSurfaces[surface] == 1, "The main actor must run while drawable acquisition waits.")
        #expect(backend.inFlight.isEmpty)
        let removal = Task { await backend.removeSurface(surface) }
        while backend.surfaces[surface] != nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(backend.surfaces[surface] == nil)
        #expect(layer.device != nil, "The surface must stay attached while acquisition is pending.")
        layer.drawableSize = CGSize(width: 16, height: 16)
        layer.acquisition.signal()
        layer.acquisition.signal()
        try await ticket.wait()
        #expect(layer.drawableSize == CGSize(width: 8, height: 8))
        await removal.value
        #expect(layer.device == nil)
        await device.close()
    } catch {
        layer.acquisition.signal()
        await device.close()
        await backend.removeSurface(surface)
        throw error
    }
}

private final class WaitingMetalLayer: CAMetalLayer {
    let acquisition = DispatchSemaphore(value: 0)

    override func nextDrawable() -> (any CAMetalDrawable)? {
        guard acquisition.wait(timeout: .now() + .seconds(2)) == .success else { return nil }
        return super.nextDrawable()
    }
}
#endif

@MainActor
@Test func metalPresentAdmitsCommandsAndBoundsPendingPresentations() async throws {
    let layer = CAMetalLayer()
    let backend = try MetalBackend.makeDevice(surface: MetalPresentationSurface(layer: layer))
    #if os(macOS)
    #expect(layer.maximumDrawableCount == 2)
    #endif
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
        #if os(macOS)
        let third = try await device.present(target)
        let expected = 3
        #else
        let expected = 2
        #endif
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while (backend.resourceCountsForTesting().batches < expected || backend.pendingPresents.isEmpty), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        let queued = backend.resourceCountsForTesting().batches
        let waiting = backend.pendingPresents.count
        await release.release()
        #expect(queued == expected)
        #expect(waiting == 1)
        try await first.wait()
        _ = try await draw.wait()
        try await second.wait()
        #if os(macOS)
        try await third.wait()
        #endif
        await device.close()
    } catch {
        await release.release()
        await device.close()
        throw error
    }
}
#endif
