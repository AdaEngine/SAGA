#if os(macOS)
import Metal
import QuartzCore
import SAGABackend
import SAGACore
@testable import SAGAMetal
import SAGATypes
import Testing

@MainActor
@Test func metalPresentResizesAndClosesOneSurfaceWhileAnotherContinues() async throws {
    let firstLayer = CAMetalLayer()
    let peerLayer = CAMetalLayer()
    let originalDrawableCount = firstLayer.maximumDrawableCount
    let backend = try MetalBackend.makePresentableDevice()
    let firstSurface = try backend.addSurface(MetalPresentationSurface(layer: firstLayer))
    let peerSurface = try backend.addSurface(MetalPresentationSurface(layer: peerLayer))
    let device = try await Device.make(backend: backend)
    let retirement = PresentationRetirementGates()
    do {
        let first = try await device.createTexture(.init(width: 128, height: 96, format: .bgra8Unorm, usage: .copySource))
        let resized = try await device.createTexture(.init(width: 160, height: 100, format: .bgra8Unorm, usage: .copySource))
        let peer = try await device.createTexture(.init(width: 120, height: 80, format: .bgra8Unorm, usage: .copySource))
        backend.setRetirementHookForTesting { await retirement.hold() }

        let firstTicket = try await device.present(first, surface: firstSurface)
        try await retirement.arrivals[0].wait(timeout: .seconds(3))
        #expect(firstLayer.drawableSize == CGSize(width: 128, height: 96))
        let resizedTicket = try await device.present(resized, surface: firstSurface)
        try await retirement.arrivals[1].wait(timeout: .seconds(3))
        #expect(firstLayer.drawableSize == CGSize(width: 160, height: 100))
        let widths = backend.inFlight.sorted(by: { $0.key < $1.key }).compactMap {
            ($0.value.drawable as? any CAMetalDrawable)?.texture.width
        }
        #expect(widths == [128, 160])

        let peerTicket = try await device.present(peer, surface: peerSurface)
        let removal = Task { await backend.removeSurface(firstSurface) }
        try await waitForPresentationState { backend.surfaces[firstSurface] == nil && backend.pendingPresents.count == 1 }
        #expect(firstLayer.device != nil)

        await retirement.releases[0].release()
        try await retirement.arrivals[2].wait(timeout: .seconds(3))
        #expect(firstLayer.device != nil, "The resized drawable is still in flight.")
        #expect(peerLayer.drawableSize == CGSize(width: 120, height: 80))
        #expect(backend.resourceCountsForTesting().batches == 2)

        await retirement.releases[1].release()
        try await waitForPresentationState { firstLayer.device == nil }
        #expect(firstLayer.maximumDrawableCount == originalDrawableCount)
        #expect(peerLayer.device != nil)
        #expect(backend.resourceCountsForTesting().batches == 1)

        await retirement.releases[2].release()
        try await firstTicket.wait()
        try await resizedTicket.wait()
        try await peerTicket.wait()
        await removal.value
        try await device.present(peer, surface: peerSurface).wait()
        await backend.removeSurface(peerSurface)
        await device.close()
    } catch {
        for release in retirement.releases { await release.release() }
        await device.close()
        await backend.removeSurface(firstSurface)
        await backend.removeSurface(peerSurface)
        throw error
    }
}

@MainActor
private func waitForPresentationState(_ ready: () -> Bool) async throws {
    let deadline = ContinuousClock.now.advanced(by: .seconds(3))
    while !ready(), ContinuousClock.now < deadline {
        try await Task.sleep(for: .milliseconds(1))
    }
    try #require(ready())
}

private actor PresentationRetirementGates {
    let arrivals = [BackendCompletion(), BackendCompletion(), BackendCompletion()]
    let releases = [Gate(), Gate(), Gate()]
    private var next = 0

    func hold() async {
        guard next < arrivals.count else { return }
        let index = next
        next += 1
        await arrivals[index].finish(.success(()))
        await releases[index].wait()
    }
}
#endif
