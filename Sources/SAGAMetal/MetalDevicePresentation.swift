import SAGABackend
import SAGAShaderIR
import SAGATypes
#if canImport(Metal)
import Metal
#endif
#if canImport(QuartzCore)
import QuartzCore
#endif

extension MetalDevice: PipelinedPresentationBackendDevice {
    #if os(macOS)
    private static let pipelinedPresentLimit = 2
    #else
    private static let pipelinedPresentLimit = 1
    #endif

    public func present(
        _ submission: Submission, source: ResourceID, surface: UInt32, onSubmitted: @escaping @Sendable () -> Void
    ) async throws {
        #if canImport(Metal) && canImport(QuartzCore)
        // Device admits submissions in order at commit. A slot stays occupied until GPU retirement.
        while acquiringDrawable || presentationCount >= Self.pipelinedPresentLimit {
            await withCheckedContinuation { pendingPresents.append($0) }
        }
        #endif
        try await encodePresent(submission, source: source, surface: surface, callback: onSubmitted, limit: Self.pipelinedPresentLimit)
    }

    public func present(_ submission: Submission, source: ResourceID) async throws {
        try await present(submission, source: source, surface: 0)
    }

    #if canImport(Metal) && canImport(QuartzCore)
    private var presentationCount: Int { presentingSurfaces.values.reduce(0, +) }

    private func wakePresentWaiters() {
        let waiters = pendingPresents
        pendingPresents.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    /// Native device for configuring a MetalKit view before attaching its layer.
    public var metalDevice: any MTLDevice { native }

    public func addSurface(_ surface: MetalPresentationSurface) throws -> UInt32 {
        try requireActive()
        guard supportsPresentation else { throw GPUError.unsupported("Metal device was created without presentation") }
        guard nextSurfaceID < UInt32.max else { throw GPUError.validation("Metal surface IDs exhausted") }
        try surface.attach(to: native)
        nextSurfaceID += 1
        surfaces[nextSurfaceID] = surface
        return nextSurfaceID
    }

    public func removeSurface(_ id: UInt32) async {
        guard let surface = surfaces.removeValue(forKey: id) else { return }
        if presentingSurfaces[id] != nil {
            await withCheckedContinuation { surfaceRetirements[id] = $0 }
        }
        surface.detach()
    }
    #endif

    public func present(_ submission: Submission, source: ResourceID, surface id: UInt32) async throws {
        try await encodePresent(submission, source: source, surface: id, callback: nil)
    }

    private func encodePresent(
        _ submission: Submission, source: ResourceID, surface id: UInt32,
        callback: (@Sendable () -> Void)?, limit: Int = 1
    ) async throws {
        try requireActive()
        #if canImport(Metal) && canImport(QuartzCore)
        guard let surface = surfaces[id] else { throw GPUError.unsupported("Metal backend does not have the requested surface") }
        guard presentationCount < limit else { throw GPUError.validation("Metal device is at its pending presentation limit") }
        guard submission.resources.contains(source), let texture = textures[source],
              texture.descriptor.format.isNormalizedColor, texture.descriptor.sampleCount == 1,
              texture.descriptor.dimension == .d2, texture.descriptor.arrayLayerCount == 1,
              texture.descriptor.usage.contains(.copySource) else {
            throw GPUError.validation("Unpinned or invalid Metal presentation source")
        }
        let descriptor = texture.descriptor
        presentingSurfaces[id, default: 0] += 1
        defer {
            let remaining = presentingSurfaces[id, default: 1] - 1
            if remaining == 0 {
                presentingSurfaces.removeValue(forKey: id)
                surfaceRetirements.removeValue(forKey: id)?.resume()
            } else {
                presentingSurfaces[id] = remaining
            }
            wakePresentWaiters()
        }
        let pipeline: any MTLRenderPipelineState
        if let surfacePipeline {
            pipeline = surfacePipeline
        } else {
            pipeline = try MetalSurfaceCopy.makePipeline(device: native)
            surfacePipeline = pipeline
        }
        // Keep the reservation through acquisition so SAGA cannot resize or detach
        // the layer during the wait. The submission callback still runs at commit.
        let drawable: any CAMetalDrawable
        do {
            acquiringDrawable = true
            defer {
                acquiringDrawable = false
                if presentationCount < Self.pipelinedPresentLimit { wakePresentWaiters() }
            }
            drawable = try await surface.acquire(width: descriptor.width, height: descriptor.height)
        }
        try requireActive()
        guard let commands = queue.makeCommandBuffer() else { throw GPUError.outOfMemory }
        let clear = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        var initialized: [ResourceID: Set<TextureSubresource>] = [:]
        try initializeTexture(source, level: 0, on: commands, initialized: &initialized)
        let encoder = try renderEncoder(commands, target: drawable.texture, clear: clear)
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(texture.native, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        commands.present(drawable)
        try await commit(Batch(commandBuffer: commands, buffers: [], pipelines: [], textures: [texture.native],
                               samplers: [], renderPipelines: [.init(fragmentAccelerationIndices: [:], pipeline: pipeline, depth: nil, writesDepth: false,
                                                       usesVertexPulling: false, vertexRuntimeLengths: [], fragmentRuntimeLengths: [],
                                                       vertexExternalTextures: [], fragmentExternalTextures: [],
                                                       fragmentTextureAtomicGuardBufferIndex: nil,
                                                       vertexImmediateBufferIndex: nil, fragmentImmediateBufferIndex: nil)],
                               drawable: drawable), initialized: initialized, onSubmitted: callback)
        #else
        throw GPUError.unsupported("Metal presentation is unavailable")
        #endif
    }
}
