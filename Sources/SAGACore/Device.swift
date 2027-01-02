import SAGATypes
import SAGABackend
import SAGAShaderIR

private actor DeviceIdentities {
    static let shared = DeviceIdentities()
    private var next: UInt64 = 0
    func allocate() throws -> UInt64 {
        guard next < UInt64.max else { throw GPUError.outOfMemory }
        next += 1
        return next
    }
}

public struct ErrorScope: Hashable, Sendable {
    fileprivate let device: UInt64
    fileprivate let serial: UInt64
}

public struct SubmissionTicket: Sendable {
    public let sequence: UInt64
    fileprivate let completion: Task<Void, Error>

    /// Cancelling a waiter does not cancel already accepted GPU work.
    public func wait() async throws {
        try Task.checkCancellation()
        try await completion.value
        try Task.checkCancellation()
    }
}

public struct CommandTicket: Sendable {
    public let sequence: UInt64
    fileprivate let completion: Task<[[UInt32]], Error>

    public func wait() async throws -> [[UInt32]] {
        try Task.checkCancellation()
        let result = try await completion.value
        try Task.checkCancellation()
        return result
    }
}

public actor Device {
    public nonisolated let capabilities: DeviceCapabilities
    public nonisolated let identity: UInt64
    public nonisolated let supportsPresentation: Bool
    private let backend: any BackendDevice
    private enum ResourceKind: Equatable { case buffer, texture, externalTexture, sampler, textureView, querySet, accelerationStructure, meshPipeline }
    private enum ResourceDescriptor {
        case buffer(BufferDescriptor)
        case texture(TextureDescriptor)
        case externalTexture(ExternalTextureDescriptor)
        case planarExternalTexture(PlanarExternalTextureDescriptor)
        case sampler(SamplerDescriptor)
        case textureView(TextureViewResource)
        case querySet(QuerySetDescriptor)
        case accelerationStructure(AccelerationStructureDescriptor)
        case meshPipeline(MeshPipeline)

        var kind: ResourceKind {
            switch self {
            case .buffer: .buffer
            case .texture: .texture
            case .externalTexture, .planarExternalTexture: .externalTexture
            case .sampler: .sampler
            case .textureView: .textureView
            case .querySet: .querySet
            case .accelerationStructure: .accelerationStructure
            case .meshPipeline: .meshPipeline
            }
        }
        var buffer: BufferDescriptor? {
            if case .buffer(let value) = self { return value }
            return nil
        }
        var texture: TextureDescriptor? {
            if case .texture(let value) = self { return value }
            return nil
        }
        var sampler: SamplerDescriptor? {
            if case .sampler(let descriptor) = self { return descriptor }
            return nil
        }
        var textureView: TextureViewResource? {
            if case .textureView(let value) = self { return value }
            return nil
        }
        var externalPlanes: [ResourceID] {
            if case .planarExternalTexture(let descriptor) = self { return descriptor.planes }
            return []
        }
        var querySet: QuerySetDescriptor? {
            if case .querySet(let descriptor) = self { return descriptor }
            return nil
        }
    }
    // Only the device actor mutates a resource. Draws repeatedly pin the same allocations.
    private final class Resource {
        init(descriptor: ResourceDescriptor) { self.descriptor = descriptor }

        let descriptor: ResourceDescriptor
        var ready = false
        var destroyed = false
        var uses = 0
        var mapping: MappingSession?
    }
    private var accelerationDependencies: [ResourceID: Set<ResourceID>] = [:]
    private var builtAccelerationStructures: Set<ResourceID> = []
    // Keep the newest build of each destination until that exact submission retires.
    private var pendingAccelerationBuilds: [ResourceID: CommandTicket] = [:]
    private struct MappingSession {
        enum Phase { case queued, opening, mapped, closing }
        let handle: BufferMapping
        var phase: Phase
        var accessTail: Task<Void, Never>?
        var closeWaiters: [CheckedContinuation<Void, Error>] = []
    }
    private struct Scope {
        let token: ErrorScope
        let filter: ErrorFilter
        var error: GPUError?
        var pending = 0
        var popped = false
        var waiter: CheckedContinuation<GPUError?, Never>?
    }
    private var resources: [ResourceID: Resource] = [:]
    private var nextResource: UInt64 = 0
    private var nextMapping: UInt64 = 0
    private var nextSubmission: UInt64 = 0
    private var nextScope: UInt64 = 0
    private var scopes: [ErrorScope: Scope] = [:]
    private var activeScopes: [ErrorScope] = []
    private var pendingOperations = 0
    private var idleWaiters: [CheckedContinuation<Void, Never>] = []
    private var uncaptured: [GPUError] = []
    private var loss: GPUError?
    /// Waits for the actual previous operation. A separate forwarding task per GPU submission adds a scheduler hop.
    private var tail: (@Sendable () async -> Void)?
    /// Only another operation on the same pipelined native queue can follow submission before retirement.
    private var submissionTail: (@Sendable () async -> Void)?

    private init(identity: UInt64, backend: any BackendDevice) {
        self.identity = identity
        self.backend = backend
        self.capabilities = backend.capabilities
        self.supportsPresentation = (backend as? any PresentationBackendDevice)?.supportsPresentation == true
    }

    public static func make(backend: any BackendDevice, requiredFeatures: Set<GPUFeature> = []) async throws -> Device {
        try Task.checkCancellation()
        try backend.capabilities.require(requiredFeatures)
        let identity = try await DeviceIdentities.shared.allocate()
        try Task.checkCancellation()
        return Device(identity: identity, backend: backend)
    }

    private func requireActive() throws {
        if let loss { throw loss }
    }

    private func record(_ error: GPUError, in tokens: [ErrorScope]? = nil) {
        if let token = (tokens ?? activeScopes).reversed().first(where: { scopes[$0]?.filter.matches(error) == true }) {
            if scopes[token]?.error == nil { scopes[token]?.error = error }
        } else {
            uncaptured.append(error)
        }
    }

    private func beginOperation() -> [ErrorScope] {
        pendingOperations += 1
        for token in activeScopes { scopes[token]!.pending += 1 }
        return activeScopes
    }

    private func endOperation(_ tokens: [ErrorScope]) {
        for token in tokens {
            scopes[token]!.pending -= 1
            if let scope = scopes[token], scope.popped && scope.pending == 0 {
                scopes.removeValue(forKey: token)
                scope.waiter?.resume(returning: scope.error)
            }
        }
        pendingOperations -= 1
        if pendingOperations == 0 {
            let waiters = idleWaiters; idleWaiters.removeAll()
            for waiter in waiters { waiter.resume() }
        }
    }

    private func normalize(_ error: any Error) -> GPUError {
        (error as? GPUError) ?? .backendFailure(String(describing: error))
    }

    public func createBuffer(_ descriptor: BufferDescriptor) async throws -> ResourceID {
        try await createResource { .buffer(descriptor) }
    }

    public func createTexture(_ descriptor: TextureDescriptor) async throws -> ResourceID {
        try await createResource { .texture(descriptor) }
    }

    public func importExternalTexture(_ descriptor: ExternalTextureDescriptor) async throws -> ResourceID {
        try await createResource { .externalTexture(descriptor) }
    }

    public func importExternalTexture(_ descriptor: PlanarExternalTextureDescriptor) async throws -> ResourceID {
        try await createResource { .planarExternalTexture(descriptor) }
    }

    public func destroyExternalTexture(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .externalTexture)
    }

    public func createSampler(_ descriptor: SamplerDescriptor = .init()) async throws -> ResourceID {
        try await createResource { .sampler(descriptor) }
    }

    public func createAccelerationStructure(_ descriptor: AccelerationStructureDescriptor) async throws -> ResourceID {
        try await createResource { .accelerationStructure(descriptor) }
    }

    public func createQuerySet(_ descriptor: QuerySetDescriptor) async throws -> ResourceID {
        try await createResource { .querySet(descriptor) }
    }

    public func createTextureView(texture: ResourceID, _ descriptor: TextureViewDescriptor = .init()) async throws -> ResourceID {
        try await createResource {
            try requireResource(texture)
            guard let parent = resources[texture]?.descriptor.texture else {
                throw GPUError.validation("Texture view requires a texture resource")
            }
            return .textureView(.init(texture: texture, levels: try descriptor.mipLevels(in: parent), aspect: descriptor.aspect,
                                      layers: try descriptor.arrayLayers(in: parent), dimension: descriptor.resolvedDimension(in: parent)))
        }
    }

    private func createResource(_ describe: () throws -> ResourceDescriptor) async throws -> ResourceID {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            let descriptor = try describe()
            let allocate: (ResourceID) async throws -> Void
            switch descriptor {
            case .meshPipeline:
                throw GPUError.validation("Mesh pipelines require stage artifacts")
            case .buffer(let value):
                try value.validate(against: capabilities)
                if value.mappedAtCreation { _ = try mappingBackend() }
                let backend = backend
                allocate = { try await backend.allocateBuffer(id: $0, descriptor: value) }
            case .texture(let value):
                try value.validate(against: capabilities)
                guard let render = backend as? any RenderBackendDevice else {
                    throw GPUError.unsupported("Backend does not implement textures")
                }
                allocate = { try await render.allocateTexture(id: $0, descriptor: value) }
            case .externalTexture(let value):
                let external = try externalTextureBackend()
                guard value.videoFrame != 0 else { throw GPUError.validation("Invalid VideoFrame token") }
                allocate = { try await external.allocateExternalTexture(id: $0, descriptor: value) }
            case .planarExternalTexture(let value):
                guard let external = backend as? any PlanarExternalTextureBackendDevice, external.supportsExternalTextures else {
                    throw GPUError.unsupported("Backend does not support planar external textures")
                }
                try validateExternalPlanes(value)
                allocate = { try await external.allocatePlanarExternalTexture(id: $0, descriptor: value) }
            case .sampler(let value):
                try value.validate()
                if value.usesBorder { try capabilities.require([.addressModeClampToBorder]) }
                guard let sampler = backend as? any SamplerBackendDevice else {
                    throw GPUError.unsupported("Backend does not implement samplers")
                }
                allocate = { try await sampler.allocateSampler(id: $0, descriptor: value) }
            case .textureView(let view):
                guard let renderer = backend as? any TextureViewBackendDevice else {
                    throw GPUError.unsupported("Backend does not implement texture views")
                }
                allocate = { try await renderer.allocateTextureView(id: $0, texture: view.texture, descriptor: view.descriptor) }
            case .accelerationStructure(let value):
                guard value.capacity != .triangles(0), value.capacity != .instances(0) else {
                    throw GPUError.validation("Acceleration structure capacity must be nonzero")
                }
                guard let accelerationBackend = backend as? any AccelerationStructureBackendDevice else {
                    throw GPUError.unsupported("Backend does not implement acceleration structures")
                }
                allocate = { try await accelerationBackend.allocateAccelerationStructure(id: $0, descriptor: value) }
            case .querySet(let value):
                try value.validate(against: capabilities)
                guard let queryBackend = backend as? any QuerySetBackendDevice else {
                    throw GPUError.unsupported("Backend does not implement query sets")
                }
                allocate = { try await queryBackend.allocateQuerySet(id: $0, descriptor: value) }
            }
            guard nextResource < UInt64.max else { throw GPUError.outOfMemory }
            nextResource += 1
            let id = ResourceID(device: identity, serial: nextResource)
            resources[id] = Resource(descriptor: descriptor)
            do {
                try await allocate(id)
                try Task.checkCancellation()
                try requireActive()
                if let view = descriptor.textureView { try requireResource(view.texture) }
                for plane in descriptor.externalPlanes { try requireResource(plane) }
                if let buffer = descriptor.buffer, buffer.mappedAtCreation {
                    _ = try installMapping(id, mode: .write, offset: 0, size: buffer.size, phase: .mapped)
                }
                resources[id]?.ready = true
                return id
            } catch {
                resources.removeValue(forKey: id)
                await retire(id, kind: descriptor.kind)
                throw error
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let normalized = normalize(error)
            if case .deviceLost(let reason) = normalized { await lose(reason: reason) }
            else { record(normalized, in: operationScopes) }
            throw normalized
        }
    }

    private func requireResource(_ id: ResourceID) throws {
        guard id.device == identity, let resource = resources[id], resource.ready, !resource.destroyed else {
            let state = resources[id].map { "ready: \($0.ready), destroyed: \($0.destroyed)" } ?? "not registered"
            throw GPUError.validation("Unknown, foreign or destroyed resource \(id) (\(state), device \(id.device) vs \(identity))")
        }
        if let view = resource.descriptor.textureView,
           resources[view.texture]?.destroyed != false {
            throw GPUError.validation("Texture view has a destroyed parent texture")
        }
        for plane in resource.descriptor.externalPlanes { try requireResource(plane) }
    }

    private func validateExternalPlanes(_ descriptor: PlanarExternalTextureDescriptor) throws {
        guard descriptor.planes.count == descriptor.format.planeComponents.count else {
            throw GPUError.validation("Invalid external texture plane count or extent")
        }
        var first: (width: UInt32, height: UInt32)?
        for (index, plane) in descriptor.planes.enumerated() {
            try requireResource(plane)
            let view = resources[plane]?.descriptor.textureView
            guard let texture = resources[view?.texture ?? plane]?.descriptor.texture else {
                throw GPUError.validation("External texture planes must be textures or views")
            }
            let extent = try descriptor.planeExtent(at: index, texture: texture, view: view, capabilities: capabilities)
            if index == 0 { first = extent }
        }
        guard let first else { throw GPUError.validation("External texture requires a first plane") }
        _ = try descriptor.parameterWords(planeWidth: first.width, planeHeight: first.height)
    }

    private func requireGPUResource(_ id: ResourceID) throws {
        try requireResource(id)
        guard resources[id]?.mapping == nil else { throw GPUError.validation("Buffer is mapped or has a pending mapping") }
    }

    public func validateResource(_ id: ResourceID) throws {
        do { try requireActive(); try requireResource(id) }
        catch { let error = normalize(error); record(error); throw error }
    }

    /// Non-filtering slots accept nearest samplers and permit unfilterable float textures.
    public func createComputePipeline(
        _ shader: ComputeShaderArtifact, nonFilteringSamplers: Set<ComputeBindingSlot> = []
    ) async throws -> ComputePipeline {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            let size = shader.workgroupSize
            try capabilities.requireComputeWorkgroupSize(x: size.x, y: size.y, z: size.z)
            try capabilities.requireWorkgroupStorageSize(shader.workgroupStorageByteSize)
            if !shader.externalTextures.isEmpty { _ = try externalTextureBackend() }
            if shader.requiresShaderF16 { try capabilities.require([.shaderF16]) }
            if shader.requiresShaderInt16 { try capabilities.require([.shaderInt16]) }
            if shader.requiresShaderInt64 { try capabilities.require([.shaderInt64]) }
            try capabilities.requireShaderInt64Atomics(minMax: shader.requiresShaderInt64AtomicMinMax,
                                                      allOps: shader.requiresShaderInt64AtomicAllOps)
            if shader.requiresSubgroups { try capabilities.require([.subgroups]) }
            if shader.requiresCooperativeMatrix { try capabilities.require([.cooperativeMatrix]) }
            if shader.requiresSubgroupUniformity { try capabilities.require([.subgroupUniformity]) }
            try capabilities.requireSubgroupSize(shader.requiredSubgroupSize)
            if shader.requiresSubgroupID { try capabilities.require([.subgroupID]) }
            if shader.requiresLinearIndexing { try capabilities.require([.linearIndexing]) }
            if shader.requiresUniformBufferStandardLayout {
                try capabilities.require([.uniformBufferStandardLayout])
            }
            if !shader.accelerationStructures.isEmpty, !(backend is any ComputeAccelerationStructureBackendDevice) {
                throw GPUError.unsupported("Compute acceleration structure bindings are not supported")
            }
            guard let compute = backend as? any ComputeBackendDevice else {
                throw GPUError.unsupported("Backend does not implement compute pipelines")
            }
            guard nextResource < UInt64.max else { throw GPUError.outOfMemory }
            nextResource += 1
            let pipeline = try ComputePipeline(
                id: ResourceID(device: identity, serial: nextResource), shader: shader, nonFilteringSamplers: nonFilteringSamplers)
            try capabilities.requireImmediateSize(pipeline.immediateByteSize)
            do {
                try await compute.allocateComputePipeline(pipeline, shader: shader)
                try Task.checkCancellation()
                try requireActive()
                return pipeline
            } catch {
                await compute.destroyComputePipeline(id: pipeline.id)
                throw error
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let normalized = normalize(error)
            if case .deviceLost(let reason) = normalized { await lose(reason: reason) }
            else { record(normalized, in: operationScopes) }
            throw normalized
        }
    }

    /// Pass nil for the fragment stage to render to a depth or stencil attachment only.
    /// Non-filtering sampler slots apply to both shader stages.
    public func createRenderPipeline(
        vertex: RenderStageArtifact, fragment: RenderStageArtifact?, colorFormat: TextureFormat?,
        vertexBuffers: [VertexBufferLayout] = [], depthState: RenderDepthState? = nil, sampleCount: UInt32 = 1,
        sampleMask: UInt32 = .max, alphaToCoverageEnabled: Bool = false, primitive: RenderPrimitiveState = .init(),
        colorState: RenderColorState = .init(), additionalColorTargets: [UInt32: RenderColorTarget] = [:],
        nonFilteringSamplers: Set<ComputeBindingSlot> = [], multiviewMask: UInt32? = nil
    ) async throws -> RenderPipeline {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            if !vertex.externalTextures.isEmpty || fragment?.externalTextures.isEmpty == false { _ = try externalTextureBackend() }
            if !vertex.accelerationStructures.isEmpty || fragment?.accelerationStructures.isEmpty == false {
                try capabilities.require([.rayQuery])
            }
            if vertex.requiresShaderF16 || fragment?.requiresShaderF16 == true { try capabilities.require([.shaderF16]) }
            if vertex.requiresShaderInt16 || fragment?.requiresShaderInt16 == true { try capabilities.require([.shaderInt16]) }
            if vertex.requiresShaderInt64 || fragment?.requiresShaderInt64 == true { try capabilities.require([.shaderInt64]) }
            try capabilities.requireShaderInt64Atomics(
                minMax: vertex.requiresShaderInt64AtomicMinMax || fragment?.requiresShaderInt64AtomicMinMax == true,
                allOps: vertex.requiresShaderInt64AtomicAllOps || fragment?.requiresShaderInt64AtomicAllOps == true)
            if vertex.requiresSubgroups || fragment?.requiresSubgroups == true { try capabilities.require([.subgroups]) }
            if vertex.requiresSubgroupUniformity || fragment?.requiresSubgroupUniformity == true {
                try capabilities.require([.subgroupUniformity])
            }
            if fragment?.usesDualSourceBlending == true || (colorFormat != nil && colorState.usesSecondBlendSource) ||
                additionalColorTargets.values.contains(where: { $0.colorState.usesSecondBlendSource }) {
                try capabilities.require([.dualSourceBlending])
            }
            if fragment?.readsPrimitiveIndex == true { try capabilities.require([.primitiveIndex]) }
            if fragment?.requiresBarycentrics == true { try capabilities.require([.shaderBarycentrics]) }
            if fragment?.earlyDepthTest != nil { try capabilities.require([.shaderEarlyDepthTest]) }
            if primitive.unclippedDepth { try capabilities.require([.depthClipControl]) }
            try primitive.requirePolygonMode(capabilities)
            if vertex.requiresUniformBufferStandardLayout || fragment?.requiresUniformBufferStandardLayout == true {
                try capabilities.require([.uniformBufferStandardLayout])
            }
            guard colorFormat?.isColorAttachment ?? true else {
                throw GPUError.validation("Render pipeline requires a supported color attachment format")
            }
            guard depthState?.format.isDepthStencil ?? true else {
                throw GPUError.validation("Render pipeline requires a supported depth format")
            }
            guard vertex.stage == .vertex, fragment.map({ $0.stage == .fragment }) ?? true else {
                throw GPUError.validation("Render pipeline requires vertex and fragment stages")
            }
            try capabilities.validateInterstageInterfaces(vertex: vertex, fragment: fragment, topology: primitive.topology,
                                                         multiviewMask: multiviewMask)
            let formats = try VertexBufferLayout.validate(vertexBuffers, against: capabilities)
            if let pulling = vertex.metalVertexPullingLayout, pulling != VertexBufferLayout.metalPullingSignature(vertexBuffers) {
                throw GPUError.validation("Vertex buffers do not match the Metal pulling layout")
            }
            guard vertex.vertexInputs.allSatisfy({ input in
                guard let format = formats[input.location] else { return false }
                switch (input.scalar, format.dataType) {
                case (.f16, .float), (.f32, .float), (.i32, .sint), (.u32, .uint): return true
                default: return false
                }
            }) else {
                throw GPUError.validation("Vertex layout does not provide compatible shader inputs")
            }
            guard let render = backend as? any RenderBackendDevice else {
                throw GPUError.unsupported("Backend does not implement render pipelines")
            }
            guard nextResource < UInt64.max else { throw GPUError.outOfMemory }
            nextResource += 1
            let pipeline = try RenderPipeline(id: .init(device: identity, serial: nextResource), colorFormat: colorFormat,
                                              vertexBuffers: vertexBuffers, depthState: depthState, sampleCount: sampleCount,
                                              sampleMask: sampleMask, alphaToCoverageEnabled: alphaToCoverageEnabled,
                                              primitive: primitive, colorState: colorState, additionalColorTargets: additionalColorTargets,
                                              vertex: vertex, fragment: fragment, nonFilteringSamplers: nonFilteringSamplers,
                                              capabilities: capabilities, multiviewMask: multiviewMask)
            try pipeline.validateBindGroupsPlusVertexBuffers(against: capabilities)
            do {
                try await render.allocateRenderPipeline(pipeline, vertex: vertex, fragment: fragment)
                try Task.checkCancellation()
                try requireActive()
                return pipeline
            } catch {
                await render.destroyRenderPipeline(id: pipeline.id)
                throw error
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let normalized = normalize(error)
            if case .deviceLost(let reason) = normalized { await lose(reason: reason) }
            else { record(normalized, in: operationScopes) }
            throw normalized
        }
    }

    /// Creates the single-color mesh pipeline profile.
    public func createMeshPipeline(task: TaskStageArtifact? = nil, mesh: MeshStageArtifact,
                                   fragment: RenderStageArtifact, colorFormat: TextureFormat, sampleCount: UInt32 = 1, sampleMask: UInt32 = .max, alphaToCoverageEnabled: Bool = false, depthState: RenderDepthState? = nil, primitive: RenderPrimitiveState = .init()) async throws -> MeshPipeline {
        try await createMeshPipeline(task: task, mesh: mesh, fragment: fragment, colorFormats: [0: colorFormat], sampleCount: sampleCount, sampleMask: sampleMask, alphaToCoverageEnabled: alphaToCoverageEnabled, depthState: depthState, primitive: primitive)
    }

    public func createMeshPipeline(task: TaskStageArtifact? = nil, mesh: MeshStageArtifact,
                                   fragment: RenderStageArtifact, colorFormats: [UInt32: TextureFormat], sampleCount: UInt32 = 1, sampleMask: UInt32 = .max, alphaToCoverageEnabled: Bool = false, depthState: RenderDepthState? = nil, primitive: RenderPrimitiveState = .init()) async throws -> MeshPipeline {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            try capabilities.require([.meshShaders])
            func validateStageSize(_ size: IRWorkgroupSize, dimension: UInt32, total: UInt32, stage: String) throws {
                guard size.x > 0, size.y > 0, size.z > 0,
                      size.x <= dimension, size.y <= dimension, size.z <= dimension else {
                    throw GPUError.validation("\(stage) workgroup size exceeds the per-dimension limit or contains zero")
                }
                let xy = UInt64(size.x) * UInt64(size.y)
                guard xy <= UInt64(total), UInt64(size.z) <= UInt64(total) / xy else {
                    throw GPUError.validation("\(stage) workgroup size exceeds the invocation limit")
                }
            }
            try validateStageSize(mesh.workgroupSize, dimension: capabilities.maxMeshInvocationsPerDimension,
                                  total: capabilities.maxMeshInvocationsPerWorkgroup, stage: "Mesh")
            if let task {
                try validateStageSize(task.workgroupSize, dimension: capabilities.maxTaskInvocationsPerDimension,
                                      total: capabilities.maxTaskInvocationsPerWorkgroup, stage: "Task")
            }
            guard (task?.payload?.size ?? 0) <= capabilities.maxTaskPayloadSize,
                  (mesh.payload?.size ?? 0) <= capabilities.maxTaskPayloadSize else {
                throw GPUError.validation("Task payload exceeds the device limit")
            }
            guard mesh.maxVertices <= capabilities.maxMeshOutputVertices,
                  mesh.maxPrimitives <= capabilities.maxMeshOutputPrimitives else {
                throw GPUError.validation("Mesh output counts exceed the device limits")
            }
            guard primitive.topology == .triangleList, primitive.stripIndexFormat == nil else { throw GPUError.validation("Mesh topology is defined by the shader") }
            if primitive.unclippedDepth { try capabilities.require([.depthClipControl]) }
            try primitive.requirePolygonMode(capabilities)
            guard depthState?.format.isDepthStencil ?? true else { throw GPUError.validation("Invalid mesh depth format") }
            if depthState?.format == .depth32FloatStencil8 { try capabilities.require([.depth32FloatStencil8]) }
            if let state = depthState {
                guard state.bias.slopeScale.isFinite, state.bias.clamp.isFinite,
                      state.format.hasDepth || (!state.writeEnabled && state.compare == .always && state.bias == .init()),
                      state.format.hasStencil || state.stencil == nil,
                      state.bias == .init() || mesh.topology == .triangles else {
                    throw GPUError.validation("Invalid mesh depth or stencil state")
                }
            }
            if mesh.requiresSubgroups || task?.requiresSubgroups == true { try capabilities.require([.subgroups]) }
            if fragment.readsPrimitiveIndex { try capabilities.require([.primitiveIndex]) }
            if mesh.requiresShaderF16 || task?.requiresShaderF16 == true { try capabilities.require([.shaderF16]) }
            if mesh.requiresShaderInt16 || task?.requiresShaderInt16 == true { try capabilities.require([.shaderInt16]) }
            if mesh.requiresShaderInt64 || task?.requiresShaderInt64 == true || fragment.requiresShaderInt64 {
                try capabilities.require([.shaderInt64])
            }
            try capabilities.requireShaderInt64Atomics(
                minMax: mesh.requiresShaderInt64AtomicMinMax || task?.requiresShaderInt64AtomicMinMax == true || fragment.requiresShaderInt64AtomicMinMax,
                allOps: mesh.requiresShaderInt64AtomicAllOps || task?.requiresShaderInt64AtomicAllOps == true || fragment.requiresShaderInt64AtomicAllOps)
            guard let implementation = backend as? any MeshBackendDevice else {
                throw GPUError.unsupported("Backend does not implement mesh pipelines")
            }
            guard colorFormats[0] != nil, colorFormats.values.allSatisfy(\.isColorAttachment), fragment.stage == .fragment,
                  fragment.externalTextures.isEmpty,
                  fragment.immediateLayout == nil,
                  !fragment.requiresShaderF16, !fragment.requiresShaderInt16,
                  !fragment.requiresSubgroups, !fragment.requiresSubgroupUniformity,
                  !fragment.requiresDebugPrintf, !fragment.requiresBarycentrics,
                  !fragment.readsViewIndex,
                  fragment.earlyDepthTest == nil, !fragment.usesDualSourceBlending,
                  !fragment.requiresUniformBufferStandardLayout else {
                throw GPUError.unsupported("Mesh pipeline fragment interface is outside the supported profile")
            }
            guard !fragment.writesDepth || depthState?.format.hasDepth == true else {
                throw GPUError.validation("Fragment depth output requires a depth attachment")
            }
            try capabilities.validateMeshInterstageInterfaces(mesh: mesh, fragment: fragment)
            try RenderPipeline.validateColorTargetLimits(colorFormats.mapValues { .init(format: $0) }, fragment: fragment, against: capabilities)
            guard sampleCount == 1 || sampleCount == 4 else { throw GPUError.validation("Invalid mesh sample count") }
            if alphaToCoverageEnabled {
                guard sampleCount > 1 else { throw GPUError.validation("Alpha-to-coverage requires a multisampled pipeline") }
                guard !fragment.writesSampleMask else { throw GPUError.validation("Alpha-to-coverage is incompatible with fragment sample_mask output") }
                guard let format = colorFormats[0],
                      (format.isNormalizedColor || format.isSRGB8Color || format == .rgba16Float || format == .rgb10a2Unorm || format == .rgba8Snorm || (format.isNormalized16Color && format.colorAttachmentComponentCount == 4)),
                      fragment.colorOutputKind == .float, (fragment.colorOutputComponentCounts[0] ?? 0) >= 4 else {
                    throw GPUError.validation("Alpha-to-coverage requires a blendable color attachment and a fragment alpha output")
                }
            }

            for (location, colorFormat) in colorFormats {
                if sampleCount > 1 && !colorFormat.supportsMultisampledAttachment(in: capabilities) { throw GPUError.validation("Unsupported multisampled mesh color format") }
                if colorFormat.isNormalized16Color { try capabilities.require([.normalized16Textures]) }
                if let feature = colorFormat.hdrRenderFeature { try capabilities.require([feature]) }
                if colorFormat.isSnorm8Color { try capabilities.require([.snorm8Renderable]) }
                if let kind = fragment.colorOutputKinds[location] {
                    guard colorFormat.sampleType == TextureSampleType(kind: kind),
                          (fragment.colorOutputComponentCounts[location] ?? 4) >= colorFormat.colorAttachmentComponentCount else {
                        throw GPUError.validation("Fragment output does not match mesh color attachment")
                    }
                }
            }
            guard fragment.colorOutputKinds.keys.allSatisfy({ colorFormats[$0] != nil }) else {
                throw GPUError.validation("Fragment output lacks mesh color attachment")
            }
            if let task {
                guard task.payload?.size == mesh.payload?.size else { throw GPUError.validation("Task and mesh payload sizes do not match") }
            } else if mesh.payload != nil {
                throw GPUError.validation("Mesh payload requires a task stage")
            }
            guard nextResource < UInt64.max else { throw GPUError.outOfMemory }
            nextResource += 1
            let taskBuffers = try meshBufferRequirements(uniforms: task?.uniformBindings ?? [], storage: task?.storageBindings ?? [])
            let meshBuffers = try meshBufferRequirements(uniforms: mesh.uniformBindings, storage: mesh.storageBindings)
            let fragmentBuffers = try meshBufferRequirements(uniforms: fragment.uniformBindings, storage: fragment.storageBindings)
            let fragmentBindings = fragment.uniformBindings.map { ($0.binding, $0.bindingArray) }
                + fragment.storageBindings.map { ($0.binding, $0.bindingArray) }
                + fragment.sampledTextures.map { ($0.binding, $0.bindingArray) }
                + fragment.storageTextures.map { ($0.binding, $0.bindingArray) }
                + fragment.samplerBindings.map { ($0.binding, $0.bindingArray) }
            guard Set(fragmentBindings.map(\.0)).count == fragmentBindings.count else {
                throw GPUError.unsupported("Mesh fragment overlapping slots")
            }
            let taskStorageTextures = try meshStorageTextureRequirements(task?.storageTextures ?? [])
            let meshStorageTextures = try meshStorageTextureRequirements(mesh.storageTextures)
            let fragmentStorageTextures = try meshStorageTextureRequirements(fragment.storageTextures)
            try capabilities.require((task?.storageTextures ?? []).requiredStorageTextureFeatures.union(mesh.storageTextures.requiredStorageTextureFeatures).union(fragment.storageTextures.requiredStorageTextureFeatures))
            let taskHandles = try meshHandleRequirements(textures: task?.sampledTextures ?? [], samplers: task?.samplerBindings ?? [])
            let meshHandles = try meshHandleRequirements(textures: mesh.sampledTextures, samplers: mesh.samplerBindings)
            let fragmentHandles = try meshHandleRequirements(textures: fragment.sampledTextures, samplers: fragment.samplerBindings)
            let pipeline = MeshPipeline(id: .init(device: identity, serial: nextResource), colorFormats: colorFormats, sampleCount: sampleCount, sampleMask: sampleMask, alphaToCoverageEnabled: alphaToCoverageEnabled, depthState: depthState, primitive: primitive, hasTaskShader: task != nil,
                                        fragmentBufferBindings: fragmentBuffers, fragmentTextures: fragmentHandles.0, fragmentStorageTextures: fragmentStorageTextures, fragmentSamplers: fragmentHandles.1,
                                        taskBufferBindings: taskBuffers, meshBufferBindings: meshBuffers, taskTextures: taskHandles.0, meshTextures: meshHandles.0, taskSamplers: taskHandles.1, meshSamplers: meshHandles.1, taskStorageTextures: taskStorageTextures, meshStorageTextures: meshStorageTextures)
            resources[pipeline.id] = Resource(descriptor: .meshPipeline(pipeline))
            do {
                try await implementation.allocateMeshPipeline(pipeline, task: task, mesh: mesh, fragment: fragment)
                try Task.checkCancellation()
                try requireActive()
                resources[pipeline.id]?.ready = true
                return pipeline
            } catch {
                resources.removeValue(forKey: pipeline.id)
                await implementation.destroyMeshPipeline(id: pipeline.id)
                throw error
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let normalized = normalize(error)
            if case .deviceLost(let reason) = normalized { await lose(reason: reason) }
            else { record(normalized, in: operationScopes) }
            throw normalized
        }
    }

    public func destroyMeshPipeline(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .meshPipeline)
    }

    public func destroyBuffer(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .buffer)
    }

    public func destroyTexture(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .texture)
    }

    public func destroySampler(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .sampler)
    }

    public func destroyTextureView(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .textureView)
    }

    public func destroyAccelerationStructure(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .accelerationStructure)
    }

    public func destroyQuerySet(_ id: ResourceID) async throws {
        try await destroyResource(id, expected: .querySet)
    }

    private func destroyResource(_ id: ResourceID, expected: ResourceKind? = nil) async throws {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        guard id.device == identity, id.serial > 0, id.serial <= nextResource else {
            let error = GPUError.validation("Unknown or foreign resource")
            record(error, in: operationScopes); throw error
        }
        // Removed serials are retired forever; no per-destroy tombstone storage is needed.
        guard let resource = resources[id] else { return }
        if let expected, resource.descriptor.kind != expected {
            let error = GPUError.validation("Resource kind does not match destroy operation")
            record(error, in: operationScopes); throw error
        }
        guard resource.ready else {
            let error = GPUError.validation("Resource allocation has not completed")
            record(error, in: operationScopes); throw error
        }
        if resource.destroyed { return }
        resources[id]?.destroyed = true
        if let mapping = resource.mapping {
            await cancelMappingForDestroy(mapping)
            return
        }
        if resource.uses == 0 {
            resources.removeValue(forKey: id)
            await retire(id, kind: resource.descriptor.kind)
        }
    }

    private func retire(_ id: ResourceID, kind: ResourceKind) async {
        builtAccelerationStructures.remove(id)
        pendingAccelerationBuilds.removeValue(forKey: id)
        let dependencies = accelerationDependencies.removeValue(forKey: id) ?? []
        switch kind {
        case .buffer: await backend.destroyBuffer(id: id)
        case .texture: await (backend as? any RenderBackendDevice)?.destroyTexture(id: id)
        case .externalTexture: await (backend as? any ExternalTextureBackendDevice)?.destroyExternalTexture(id: id)
        case .sampler: await (backend as? any SamplerBackendDevice)?.destroySampler(id: id)
        case .textureView: await (backend as? any TextureViewBackendDevice)?.destroyTextureView(id: id)
        case .querySet: await (backend as? any QuerySetBackendDevice)?.destroyQuerySet(id: id)
        case .accelerationStructure: await (backend as? any AccelerationStructureBackendDevice)?.destroyAccelerationStructure(id: id)
        case .meshPipeline: await (backend as? any MeshBackendDevice)?.destroyMeshPipeline(id: id)
        }
        if !dependencies.isEmpty { await finish(Array(dependencies)) }
    }

    private func externalTextureBackend() throws -> any ExternalTextureBackendDevice {
        guard let external = backend as? any ExternalTextureBackendDevice, external.supportsExternalTextures else {
            throw GPUError.unsupported("Backend does not support external textures")
        }
        return external
    }

    public func submitResourceUse(_ ids: [ResourceID]) throws -> SubmissionTicket {
        let backend = backend
        let (sequence, completion) = try enqueue(ids) { submission in
            try await backend.submit(submission)
        }
        return SubmissionTicket(sequence: sequence, completion: completion)
    }

    /// Copy an offscreen color texture to the attached surface in submission order.
    public func present(_ source: ResourceID) throws -> SubmissionTicket {
        try present(source, surface: 0)
    }

    /// Copy an offscreen color texture to the selected surface in submission order.
    public func present(_ source: ResourceID, surface: UInt32) throws -> SubmissionTicket {
        let presentation: any PresentationBackendDevice
        do {
            try Task.checkCancellation()
            try requireActive()
            guard supportsPresentation, let backend = backend as? any PresentationBackendDevice else {
                throw GPUError.unsupported("Backend does not have a presentation surface")
            }
            presentation = backend
            try requireResource(source)
            guard let texture = resources[source]?.descriptor.texture, texture.format.isNormalizedColor,
                  texture.sampleCount == 1, texture.dimension == .d2, texture.arrayLayerCount == 1,
                  texture.usage.contains(.copySource) else {
                throw GPUError.validation("Presentation requires a copy-source texture")
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let error = normalize(error); record(error); throw error
        }
        if let pipelined = presentation as? any PipelinedPresentationBackendDevice, pipelined.supportsPipelinedPresentation {
            let (sequence, completion) = try enqueue(.requested([source]), pipelines: true) { submission, submitted in
                try await pipelined.present(submission, source: source, surface: surface, onSubmitted: submitted)
            }
            return SubmissionTicket(sequence: sequence, completion: completion)
        }
        let (sequence, completion) = try enqueue([source]) { submission in
            try await presentation.present(submission, source: source, surface: surface)
        }
        return SubmissionTicket(sequence: sequence, completion: completion)
    }

    /// Enqueues a byte upload. Source offsets and counts are in bytes.
    public func writeBuffer(
        _ buffer: ResourceID, offset: UInt64 = 0, bytes: [UInt8], dataOffset: UInt64 = 0, byteCount: UInt64? = nil
    ) throws -> CommandTicket {
        try submitCommands([.writeBytes(buffer: buffer, offset: offset, bytes: bytes,
                                        dataOffset: dataOffset, byteCount: byteCount)])
    }

    public func writeTexture(
        _ destination: ResourceID, data: [UInt8], layout: TextureDataLayout = .init(),
        region: TextureCopyRegion, aspect: TextureViewAspect = .all
    ) throws -> CommandTicket {
        try submitCommands([.writeTexture(destination: destination, data: data, layout: layout,
                                          region: region, aspect: aspect)])
    }

    public func submitCommands(_ commands: [BufferCommand]) throws -> CommandTicket {
        try submit(CommandList(commands))
    }

    /// Validates and queues a recorded list. Compact records are validated without rebuilding `BufferCommand` values.
    public func submit(_ list: CommandList) throws -> CommandTicket {
        let commandBackend: any CommandBackendDevice
        var commandResources = Set(list.resources)
        var usesAccelerationTracking = false
        do {
            try Task.checkCancellation()
            try requireActive()
            guard let implementation = backend as? any CommandBackendDevice else {
                throw GPUError.unsupported("Backend does not implement command submission")
            }
            commandBackend = implementation
            var descriptors: [ResourceID: BufferDescriptor] = [:]
            var textures: [ResourceID: TextureDescriptor] = [:]
            var textureViews: [ResourceID: TextureViewResource] = [:]
            var externalTextures: Set<ResourceID> = []
            var externalPlanes: [ResourceID: [ResourceID]] = [:]
            var samplerDescriptors: [ResourceID: SamplerDescriptor] = [:]
            var querySets: [ResourceID: QuerySetDescriptor] = [:]
            var accelerationStructures: [ResourceID: AccelerationStructureDescriptor] = [:]

            // Views and external planes may refer to a base texture outside the command list.
            func includeTexture(_ id: ResourceID) {
                switch resources[id]?.descriptor {
                case let .texture(texture):
                    textures[id] = texture
                case let .textureView(view):
                    textureViews[id] = view
                    textures[view.texture] = resources[view.texture]?.descriptor.texture
                default:
                    break
                }
            }
            for id in commandResources {
                try requireGPUResource(id)
                switch resources[id]?.descriptor {
                case let .buffer(buffer): descriptors[id] = buffer
                case .texture, .textureView: includeTexture(id)
                case .externalTexture: externalTextures.insert(id)
                case let .planarExternalTexture(external):
                    externalTextures.insert(id)
                    if !external.planes.isEmpty { externalPlanes[id] = external.planes }
                    for plane in external.planes { includeTexture(plane) }
                case let .sampler(sampler): samplerDescriptors[id] = sampler
                case let .querySet(querySet): querySets[id] = querySet
                case let .accelerationStructure(structure): accelerationStructures[id] = structure
                case .meshPipeline, nil: break
                }
            }
            // The same actor turn validates each direct resource exactly once.
            // includeTexture also collected the views of all external planes.
            for planeIDs in externalPlanes.values { commandResources.formUnion(planeIDs) }
            for view in textureViews.values { commandResources.insert(view.texture) }
            var availableBuilds = builtAccelerationStructures.union(pendingAccelerationBuilds.keys)
            for record in list.records {
                if record.kind != .legacy {
                    try list.validate(record, device: identity, descriptors: descriptors,
                                      maxComputeWorkgroupsPerDimension: capabilities.maxComputeWorkgroupsPerDimension)
                    continue
                }
                let command = list.command(for: record)
                if !command.skipsAccelerationTracking {
                    usesAccelerationTracking = true
                let pass = command.recordedPass.command
                if case .drawMesh(let pipeline, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _) = pass {
                    guard case .meshPipeline(let registered) = resources[pipeline.id]?.descriptor,
                          registered == pipeline else {
                        throw GPUError.validation("Unknown mesh pipeline")
                    }
                }
                if let dispatch = pass.computeDispatch, !dispatch.accelerationStructures.isEmpty {
                    guard Set(dispatch.accelerationStructures.values).isSubset(of: availableBuilds) else {
                        throw GPUError.validation("Compute acceleration structure has not been built")
                    }
                }
                let renderStructures = pass.renderAccelerationStructures
                if !renderStructures.isEmpty {
                    guard Set(renderStructures).isSubset(of: availableBuilds) else {
                        throw GPUError.validation("Render acceleration structure has not been built")
                    }
                }
                switch pass {
                case .buildAccelerationStructure(let destination, _), .buildBoxAccelerationStructure(let destination, _),
                     .buildTopLevelAccelerationStructure(let destination, _):
                    availableBuilds.insert(destination)
                default: break
                }
                if case .buildAccelerationStructure(let destination, let geometry) = command {
                    guard case .accelerationStructure(let descriptor) = resources[destination]?.descriptor,
                          case .triangles(let capacity) = descriptor.capacity,
                          geometry.triangleCount <= capacity else {
                        throw GPUError.validation("Acceleration structure destination or capacity is invalid")
                    }
                }
                if case .buildBoxAccelerationStructure(let destination, let geometry) = command {
                    guard case .accelerationStructure(let descriptor) = resources[destination]?.descriptor,
                          case .boxes(let capacity) = descriptor.capacity, geometry.count <= capacity else {
                        throw GPUError.validation("Acceleration structure destination or capacity is invalid")
                    }
                }
                if case .buildTopLevelAccelerationStructure(let destination, let instances) = command {
                    guard case .accelerationStructure(let descriptor) = resources[destination]?.descriptor,
                          case .instances(let capacity) = descriptor.capacity,
                          instances.count <= Int(capacity), instances.allSatisfy({ instance in
                              guard case .accelerationStructure(let source) = resources[instance.accelerationStructure]?.descriptor,
                                    source.capacity.isBottomLevel else { return false }
                              return true
                          }) else {
                        throw GPUError.validation("Invalid top-level acceleration structure or instances")
                    }
                    guard Set(instances.map(\.accelerationStructure)).isSubset(of: availableBuilds) else {
                        throw GPUError.validation("Top-level acceleration structure references an unbuilt BLAS")
                    }
                }
                }
                try command.validate(device: identity, descriptors: descriptors, textures: textures,
                                     samplerDescriptors: samplerDescriptors, textureViews: textureViews,
                                     maximumViewportDimension: capabilities.maxTextureDimension2D, maxVertexBuffers: capabilities.maxVertexBuffers,
                                     maxBindGroupsPlusVertexBuffers: capabilities.maxBindGroupsPlusVertexBuffers, querySets: querySets,
                                     maxMultiviewViewCount: capabilities.maxMultiviewViewCount,
                                     features: capabilities.features, externalTextures: externalTextures,
                                     externalPlanes: externalPlanes, accelerationStructures: accelerationStructures,
                                     maxComputeWorkgroupsPerDimension: capabilities.maxComputeWorkgroupsPerDimension,
                                     maxTaskWorkgroupTotalCount: capabilities.maxTaskWorkgroupTotalCount,
                                     maxTaskWorkgroupsPerDimension: capabilities.maxTaskWorkgroupsPerDimension,
                                     maxMeshWorkgroupTotalCount: capabilities.maxMeshWorkgroupTotalCount,
                                     maxMeshWorkgroupsPerDimension: capabilities.maxMeshWorkgroupsPerDimension,
                                     followsIndexedDraw: record.followsIndexedDraw)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let error = normalize(error); record(error); throw error
        }
        if !usesAccelerationTracking {
            if let pipelined = commandBackend as? any PipelinedCommandBackendDevice, pipelined.supportsPipelinedCommands {
                let (sequence, completion) = try enqueue(.validated(commandResources), pipelines: true) { submission, submitted in
                    try await pipelined.submitCommandList(submission.markingCommandsValidated(), list: list, onSubmitted: submitted)
                }
                return CommandTicket(sequence: sequence, completion: completion)
            }
            let (sequence, completion) = try enqueue(.validated(commandResources), pipelines: false) { submission, _ in
                try await commandBackend.submitCommandList(submission.markingCommandsValidated(), list: list)
            }
            return CommandTicket(sequence: sequence, completion: completion)
        }
        let buildDestinations = Set(list.legacyCommands.compactMap { command -> ResourceID? in
            if command.skipsAccelerationTracking { return nil }
            switch command.recordedPass.command {
            case .buildAccelerationStructure(let destination, _), .buildBoxAccelerationStructure(let destination, _),
                 .buildTopLevelAccelerationStructure(let destination, _): return destination
            default: return nil
            }
        })
        let queue = commandBackend as? any PipelinedAccelerationBackendDevice
        let pipelines = queue?.supportsPipelinedCommands == true
        // A pending build may fail. The latest build ticket retires after all earlier
        // builds. Unrelated commands submitted since then only need native queue order.
        let priorBuild = pipelines ? pendingAccelerationBuilds.values.max(by: { $0.sequence < $1.sequence }) : nil
        let (sequence, completion) = try enqueue(.validated(commandResources), pipelines: pipelines) { submission, submitted in
            if let priorBuild { _ = await priorBuild.completion.result }
            return try await self.submitAccelerationCommands(
                submission.markingCommandsValidated(), list: list, builds: buildDestinations,
                backend: commandBackend, onSubmitted: pipelines ? submitted : nil)
        }
        let ticket = CommandTicket(sequence: sequence, completion: completion)
        for id in buildDestinations { pendingAccelerationBuilds[id] = ticket }
        return ticket
    }

    private func submitAccelerationCommands(
        _ submission: Submission, list: CommandList, builds: Set<ResourceID>, backend: any CommandBackendDevice,
        onSubmitted: (@Sendable () -> Void)?
    ) async throws -> [[UInt32]] {
        defer {
            for id in builds where pendingAccelerationBuilds[id]?.sequence == submission.sequence {
                pendingAccelerationBuilds.removeValue(forKey: id)
            }
        }
        try requireActive()
        var available = builtAccelerationStructures
        for command in list.legacyCommands where !command.skipsAccelerationTracking {
            let pass = command.recordedPass.command
            if let dispatch = pass.computeDispatch,
               !Set(dispatch.accelerationStructures.values).isSubset(of: available) {
                throw GPUError.validation("Compute acceleration structure build did not complete")
            }
            if !Set(pass.renderAccelerationStructures).isSubset(of: available) {
                throw GPUError.validation("Render acceleration structure build did not complete")
            }
            if case .buildTopLevelAccelerationStructure(_, let instances) = pass,
               !Set(instances.map(\.accelerationStructure)).isSubset(of: available) {
                throw GPUError.validation("Top-level acceleration structure references an unbuilt BLAS")
            }
            switch pass {
            case .buildAccelerationStructure(let destination, _), .buildBoxAccelerationStructure(let destination, _),
                 .buildTopLevelAccelerationStructure(let destination, _):
                available.insert(destination)
            default: break
            }
        }
        builtAccelerationStructures.subtract(builds)
        let result: [[UInt32]]
        if let onSubmitted, let queue = backend as? any PipelinedAccelerationBackendDevice {
            result = try await queue.submitCommandList(submission, list: list, onSubmitted: onSubmitted)
        } else {
            result = try await backend.submitCommandList(submission, list: list)
        }
        var replacementDependencies: [ResourceID: Set<ResourceID>] = [:]
        for command in list.legacyCommands where !command.skipsAccelerationTracking {
            if case .buildTopLevelAccelerationStructure(let destination, let instances) = command.recordedPass.command {
                replacementDependencies[destination] = Set(instances.map(\.accelerationStructure))
            }
        }
        for (destination, next) in replacementDependencies {
            let previous = accelerationDependencies[destination, default: []]
            for id in next.subtracting(previous) { resources[id]!.uses += 1 }
            accelerationDependencies[destination] = next
            let removed = previous.subtracting(next)
            if !removed.isEmpty { await finish(Array(removed)) }
        }
        builtAccelerationStructures.formUnion(builds)
        return result
    }

    private func enqueue<Result: Sendable>(
        _ ids: [ResourceID], operation: @escaping @Sendable (Submission) async throws -> Result
    ) throws -> (UInt64, Task<Result, Error>) {
        try enqueue(.requested(ids), pipelines: false) { submission, _ in try await operation(submission) }
    }

    private enum SubmissionResources {
        case requested([ResourceID])
        /// Validated on this actor without suspending, including view parents and external planes.
        case validated(Set<ResourceID>)
    }

    private func enqueue<Result: Sendable>(
        _ inputs: SubmissionResources, pipelines: Bool,
        operation: @escaping @Sendable (Submission, @escaping @Sendable () -> Void) async throws -> Result
    ) throws -> (UInt64, Task<Result, Error>) {
        do {
            try Task.checkCancellation()
            try requireActive()
            let unique: [ResourceID]
            switch inputs {
            case let .validated(pins):
                unique = pins.sorted { $0.serial < $1.serial }
            case let .requested(ids):
                for id in ids { try requireGPUResource(id) }
                if ids.count == 1, resources[ids[0]]?.descriptor.buffer != nil {
                    unique = ids
                } else {
                    let planes = ids.flatMap { resources[$0]?.descriptor.externalPlanes ?? [] }
                    let parents = (ids + planes).compactMap { resources[$0]?.descriptor.textureView?.texture }
                    unique = Set(ids).union(planes).union(parents).sorted { $0.serial < $1.serial }
                }
            }
            guard nextSubmission < UInt64.max else { throw GPUError.outOfMemory }
            nextSubmission += 1
            for id in unique { resources[id]!.uses += 1 }
            let submission = Submission(sequence: nextSubmission, resources: unique)
            let retirementPredecessor = tail
            let predecessor = pipelines ? submissionTail ?? retirementPredecessor : retirementPredecessor
            let submitted: (stream: AsyncStream<Void>, continuation: AsyncStream<Void>.Continuation)? =
                pipelines ? AsyncStream<Void>.makeStream() : nil
            let signalSubmission: @Sendable () -> Void = { submitted?.continuation.finish() }
            let operationScopes = beginOperation()
            let completion = Task {
                defer {
                    signalSubmission()
                    if nextSubmission == submission.sequence {
                        tail = nil
                        submissionTail = nil
                    }
                    endOperation(operationScopes)
                }
                await predecessor?()
                do {
                    try requireActive()
                    let result = try await operation(submission, signalSubmission)
                    if pipelines { await retirementPredecessor?() }
                    await finish(unique)
                    return result
                } catch {
                    let error = normalize(error)
                    if pipelines { await retirementPredecessor?() }
                    if case .deviceLost(let reason) = error { await lose(reason: reason) }
                    else if error == .timeout { await lose(reason: "GPU completion timeout") }
                    else { record(error, in: operationScopes) }
                    await finish(unique)
                    throw error
                }
            }
            if let submitted {
                submissionTail = {
                    var iterator = submitted.stream.makeAsyncIterator()
                    _ = await iterator.next()
                }
            } else {
                submissionTail = nil
            }
            tail = { _ = await completion.result }
            return (nextSubmission, completion)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let error = normalize(error); record(error); throw error
        }
    }

    private func finish(_ ids: [ResourceID]) async {
        var release: [ResourceID] = []
        for id in ids {
            resources[id]!.uses -= 1
            if resources[id]!.destroyed && resources[id]!.uses == 0 { release.append(id) }
        }
        for id in release {
            if let resource = resources.removeValue(forKey: id) {
                await retire(id, kind: resource.descriptor.kind)
            }
        }
    }

    public func pushErrorScope(_ filter: ErrorFilter) throws -> ErrorScope {
        guard nextScope < UInt64.max else { throw GPUError.outOfMemory }
        nextScope += 1
        let token = ErrorScope(device: identity, serial: nextScope)
        scopes[token] = Scope(token: token, filter: filter)
        activeScopes.append(token)
        return token
    }

    public func popErrorScope(_ token: ErrorScope) async throws -> GPUError? {
        guard activeScopes.last == token else { throw GPUError.validation("Error scopes must be popped LIFO on their device") }
        activeScopes.removeLast()
        scopes[token]!.popped = true
        if scopes[token]!.pending == 0 { return scopes.removeValue(forKey: token)!.error }
        return await withCheckedContinuation { scopes[token]!.waiter = $0 }
    }

    /// Explicit owner teardown. Backends must eventually complete outstanding operations, even on loss.
    public func close() async {
        await lose(reason: "Device closed")
        if pendingOperations > 0 {
            await withCheckedContinuation { idleWaiters.append($0) }
        }
        await backend.close(owner: identity)
    }

    public func takeUncapturedErrors() -> [GPUError] {
        defer { uncaptured.removeAll() }
        return uncaptured
    }

    public func lose(reason: String) async {
        guard loss == nil else { return }
        let teardownScopes = beginOperation()
        defer { endOperation(teardownScopes) }
        let error = GPUError.deviceLost(reason)
        loss = error
        record(error)
        let ready = resources.compactMap { $0.value.ready && !$0.value.destroyed ? $0.key : nil }
        for id in ready { try? await destroyResource(id) }
    }
}

extension Device {
    public func bufferMapState(_ buffer: ResourceID) throws -> BufferMapState {
        do {
            try requireActive()
            _ = try bufferDescriptor(buffer)
            switch resources[buffer]?.mapping?.phase {
            case .mapped: return .mapped
            case nil: return .unmapped
            default: return .pending
            }
        } catch {
            let error = normalize(error)
            record(error)
            throw error
        }
    }

    /// Returns the active handle, including for a buffer created mapped.
    public func mappedBuffer(_ buffer: ResourceID) throws -> BufferMapping {
        do {
            try requireActive()
            _ = try bufferDescriptor(buffer)
            guard let session = resources[buffer]?.mapping, session.phase == .mapped else {
                throw GPUError.validation("Buffer has no active mapping")
            }
            return session.handle
        } catch {
            let error = normalize(error)
            record(error)
            throw error
        }
    }

    /// Reserves the buffer immediately and opens the mapping after accepted GPU work retires.
    public func mapBuffer(
        _ buffer: ResourceID, mode: BufferMapMode, offset: UInt64 = 0, size: UInt64? = nil
    ) async throws -> BufferMapping {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            let descriptor = try bufferDescriptor(buffer)
            let usage: BufferUsage = mode == .read ? .mapRead : .mapWrite
            guard resources[buffer]?.mapping == nil, descriptor.usage.contains(usage),
                  offset % 8 == 0, offset <= descriptor.size else {
                throw GPUError.validation("Invalid buffer mapping state, usage or offset")
            }
            let length = size ?? (descriptor.size - offset)
            guard length % 4 == 0, length <= descriptor.size - offset else {
                throw GPUError.validation("Invalid buffer mapping size")
            }
            let backend = try mappingBackend()
            let handle = try installMapping(buffer, mode: mode, offset: offset, size: length, phase: .queued)
            let predecessor = tail
            var opened = false
            do {
                await predecessor?()
                try requireActive()
                try Task.checkCancellation()
                guard resources[buffer]?.mapping?.handle == handle,
                      resources[buffer]?.mapping?.phase == .queued else { throw CancellationError() }
                resources[buffer]?.mapping?.phase = .opening
                try await backend.beginBufferMapping(id: buffer, mode: mode, offset: offset, size: length)
                opened = true
                try requireActive()
                try Task.checkCancellation()
                guard resources[buffer]?.mapping?.phase == .opening else { throw CancellationError() }
                resources[buffer]?.mapping?.phase = .mapped
                return handle
            } catch {
                let cancelled = resources[buffer]?.mapping?.handle == handle &&
                    resources[buffer]?.mapping?.phase == .closing && loss == nil
                if opened {
                    do { try await backend.endBufferMapping(id: buffer) }
                    catch {
                        resources[buffer]?.destroyed = true
                        await finishMapping(handle, error: normalize(error))
                        throw error
                    }
                }
                await finishMapping(handle)
                if cancelled { throw CancellationError() }
                throw error
            }
        } catch {
            try await reportMappingError(error, in: operationScopes)
        }
    }

    /// Copies a byte range from the mapping. Offsets are relative to the buffer.
    public func readMappedBytes(
        _ mapping: BufferMapping, offset: UInt64? = nil, size: UInt64? = nil
    ) async throws -> [UInt8] {
        try await accessMappedBuffer(mapping, offset: offset ?? mapping.offset, size: size, writable: false) {
            backend, offset, length in
            let bytes = try await backend.readMappedBytes(id: mapping.buffer, offset: offset, size: length)
            guard bytes.count == Int(length) else { throw GPUError.backendFailure("Mapped readback has an invalid size") }
            return bytes
        }
    }

    public func writeMappedBytes(_ mapping: BufferMapping, offset: UInt64, bytes: [UInt8]) async throws {
        try await accessMappedBuffer(mapping, offset: offset, size: UInt64(bytes.count), writable: true) {
            backend, offset, _ in
            try await backend.writeMappedBytes(id: mapping.buffer, offset: offset, bytes: bytes)
        }
    }

    /// Publishes mapped writes or cancels a pending mapping.
    public func unmapBuffer(_ buffer: ResourceID) async throws {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try requireActive()
            _ = try bufferDescriptor(buffer)
            guard let session = resources[buffer]?.mapping else { return }
            switch session.phase {
            case .queued:
                await finishMapping(session.handle)
            case .opening, .closing:
                resources[buffer]?.mapping?.phase = .closing
                try await withCheckedThrowingContinuation { continuation in
                    resources[buffer]!.mapping!.closeWaiters.append(continuation)
                }
            case .mapped:
                try await closeActiveMapping(session, backend: mappingBackend())
            }
        } catch {
            try await reportMappingError(error, in: operationScopes)
        }
    }

    private func bufferDescriptor(_ id: ResourceID) throws -> BufferDescriptor {
        try requireResource(id)
        guard let descriptor = resources[id]?.descriptor.buffer else {
            throw GPUError.validation("Mapping requires a buffer resource")
        }
        return descriptor
    }

    private func mappingBackend() throws -> any BufferMappingBackendDevice {
        guard let mapping = backend as? any BufferMappingBackendDevice else {
            throw GPUError.unsupported("Backend does not implement buffer mapping")
        }
        return mapping
    }

    private func installMapping(
        _ buffer: ResourceID, mode: BufferMapMode, offset: UInt64, size: UInt64, phase: MappingSession.Phase
    ) throws -> BufferMapping {
        guard nextMapping < UInt64.max else { throw GPUError.outOfMemory }
        nextMapping += 1
        let handle = BufferMapping(buffer: buffer, mode: mode, offset: offset, size: size, generation: nextMapping)
        resources[buffer]!.uses += 1
        resources[buffer]!.mapping = MappingSession(handle: handle, phase: phase)
        return handle
    }

    private func accessMappedBuffer<Result: Sendable>(
        _ handle: BufferMapping, offset: UInt64, size: UInt64?, writable: Bool,
        operation: @escaping @Sendable (any BufferMappingBackendDevice, UInt64, UInt64) async throws -> Result
    ) async throws -> Result {
        let operationScopes = beginOperation()
        defer { endOperation(operationScopes) }
        do {
            try Task.checkCancellation()
            try requireActive()
            _ = try bufferDescriptor(handle.buffer)
            guard let session = resources[handle.buffer]?.mapping, session.handle == handle, session.phase == .mapped,
                  !writable || handle.mode == .write else {
                throw GPUError.validation("Invalid or read-only mapping")
            }
            let length = try handle.accessSize(offset: offset, size: size)
            let backend = try mappingBackend()
            let predecessor = session.accessTail
            let access = Task {
                if let predecessor { await predecessor.value }
                return try await operation(backend, offset, length)
            }
            resources[handle.buffer]?.mapping?.accessTail = Task { _ = await access.result }
            let result = try await access.value
            try requireActive()
            try Task.checkCancellation()
            return result
        } catch {
            try await reportMappingError(error, in: operationScopes)
        }
    }

    private func closeActiveMapping(_ session: MappingSession, backend: any BufferMappingBackendDevice) async throws {
        let id = session.handle.buffer
        resources[id]?.mapping?.phase = .closing
        if let predecessor = session.accessTail { await predecessor.value }
        do {
            try await backend.endBufferMapping(id: id)
        } catch {
            let error = normalize(error)
            if resources[id]?.destroyed == true {
                await finishMapping(session.handle, error: error)
            } else {
                let waiters = resources[id]?.mapping?.closeWaiters ?? []
                resources[id]?.mapping?.phase = .mapped
                resources[id]?.mapping?.closeWaiters.removeAll()
                for waiter in waiters { waiter.resume(throwing: error) }
            }
            throw error
        }
        await finishMapping(session.handle)
    }

    private func cancelMappingForDestroy(_ session: MappingSession) async {
        switch session.phase {
        case .queued:
            await finishMapping(session.handle)
        case .opening:
            resources[session.handle.buffer]?.mapping?.phase = .closing
        case .mapped:
            if let backend = backend as? any BufferMappingBackendDevice {
                try? await closeActiveMapping(session, backend: backend)
            }
        case .closing:
            break
        }
    }

    private func finishMapping(_ handle: BufferMapping, error: GPUError? = nil) async {
        guard let session = resources[handle.buffer]?.mapping, session.handle == handle else { return }
        resources[handle.buffer]?.mapping = nil
        await finish([handle.buffer])
        for waiter in session.closeWaiters {
            if let error { waiter.resume(throwing: error) }
            else { waiter.resume() }
        }
    }

    private func reportMappingError(_ error: any Error, in scopes: [ErrorScope]) async throws -> Never {
        if error is CancellationError { throw CancellationError() }
        let error = normalize(error)
        if case .deviceLost(let reason) = error { await lose(reason: reason) }
        else if error == .timeout { await lose(reason: "GPU buffer mapping timeout") }
        else { record(error, in: scopes) }
        throw error
    }
}
