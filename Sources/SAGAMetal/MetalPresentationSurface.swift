import SAGATypes
#if canImport(Metal) && canImport(QuartzCore)
import Metal
import QuartzCore
#endif

public struct MetalPresentedFrame: Sendable, Equatable {
    public let width: UInt32
    public let height: UInt32
    public let presentedTime: Double
}

/// Owns configuration of an Apple Metal layer for one backend.
@MainActor
public final class MetalPresentationSurface {
    #if canImport(Metal) && canImport(QuartzCore)
    private let layer: CAMetalLayer
    private let onPresented: (@MainActor @Sendable (MetalPresentedFrame) -> Void)?
    private var attached = false
    #if os(macOS)
    private var previousDrawableCount: Int?
    #endif

    public init(layer: CAMetalLayer, onPresented: (@MainActor @Sendable (MetalPresentedFrame) -> Void)? = nil) {
        self.layer = layer
        self.onPresented = onPresented
    }

    func attach(to device: any MTLDevice) throws {
        guard !attached else { throw GPUError.validation("Metal surface already has a backend") }
        attached = true
        layer.device = device
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        layer.allowsNextDrawableTimeout = true
        #if os(macOS)
        previousDrawableCount = layer.maximumDrawableCount
        layer.maximumDrawableCount = 2
        #endif
    }

    func detach() {
        #if os(macOS)
        if let previousDrawableCount {
            layer.maximumDrawableCount = previousDrawableCount
            self.previousDrawableCount = nil
        }
        #endif
        attached = false
        layer.device = nil
    }

    func acquire(width: UInt32, height: UInt32) async throws -> any CAMetalDrawable {
        let size = CGSize(width: Int(width), height: Int(height))
        if layer.drawableSize != size { layer.drawableSize = size }
        #if os(macOS)
        let pool = MetalDrawableAcquisition(layer: layer)
        var next = await pool.nextDrawable()
        if next.map({ $0.texture.width != Int(width) || $0.texture.height != Int(height) }) == true {
            // A host view can resize the layer while acquisition is suspended.
            next = nil
            if layer.drawableSize != size { layer.drawableSize = size }
            next = await pool.nextDrawable()
        }
        #else
        let next = layer.nextDrawable()
        #endif
        guard let drawable = next else {
            throw GPUError.backendFailure("Metal surface did not supply a drawable")
        }
        guard drawable.texture.width == Int(width), drawable.texture.height == Int(height) else {
            throw GPUError.backendFailure("Metal drawable size did not match the presentation source")
        }
        #if !targetEnvironment(simulator)
        if let onPresented {
            drawable.addPresentedHandler { drawable in
                let frame = MetalPresentedFrame(width: width, height: height, presentedTime: drawable.presentedTime)
                Task { @MainActor in onPresented(frame) }
            }
        }
        #endif
        return drawable
    }

    #else
    private init() {}
    #endif
}

#if canImport(Metal) && canImport(QuartzCore)
enum MetalSurfaceCopy {
    static func makePipeline(device: any MTLDevice) throws -> any MTLRenderPipelineState {
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        struct SurfaceVertex { float4 position [[position]]; };
        vertex SurfaceVertex saga_surface_vertex(uint id [[vertex_id]]) {
            float2 point = id == 0u ? float2(-1.0, -1.0) :
                (id == 1u ? float2(3.0, -1.0) : float2(-1.0, 3.0));
            return SurfaceVertex{float4(point, 0.0, 1.0)};
        }
        fragment float4 saga_surface_fragment(
            SurfaceVertex input [[stage_in]], texture2d<float, access::read> source [[texture(0)]]) {
            return source.read(uint2(input.position.xy));
        }
        """
        do {
            let library = try device.makeLibrary(source: source, options: nil)
            guard let vertex = library.makeFunction(name: "saga_surface_vertex"),
                  let fragment = library.makeFunction(name: "saga_surface_fragment") else {
                throw GPUError.backendFailure("Metal surface copy entry point missing")
            }
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertex
            descriptor.fragmentFunction = fragment
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            return try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw GPUError.backendFailure("Metal surface copy pipeline: \(error)")
        }
    }
}
#endif
