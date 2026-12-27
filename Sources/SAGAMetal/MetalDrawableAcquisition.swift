#if os(macOS) && canImport(Metal) && canImport(QuartzCore)
import Dispatch
import Metal
import QuartzCore

/// Exposes only the blocking pool call to the worker. SAGA serializes requests
/// and keeps the surface attached while this call is outstanding.
struct MetalDrawableAcquisition: @unchecked Sendable {
    private let layer: CAMetalLayer

    @MainActor
    init(layer: CAMetalLayer) { self.layer = layer }

    func nextDrawable() async -> (any CAMetalDrawable)? {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: autoreleasepool { layer.nextDrawable() })
            }
        }
    }
}
#endif
