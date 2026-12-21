#if canImport(Metal)
import SAGACore
import SAGACompiler
@_spi(IndexedDrawGrouping) import SAGAMetal
import SAGAShaderIR
import SAGATypes
import Testing

private enum GeometryAttachments: CaseIterable, Sendable {
    case standard, temporal, motion
}

@Test(arguments: GeometryAttachments.allCases)
private func groupedMetalTransparentGeometryPreservesDepthAndBlendOrder(_ attachments: GeometryAttachments) async throws {
    let motion = attachments == .motion
    let hasStencil = attachments == .standard
    let device = try await Device.make(backend: MetalBackend.makeDevice())
    do {
        let compiler = IndependentShaderCompiler()
        let outputs = motion ? "" : "@location(2) c: vec4f, @location(3) d: vec4f,"
        let values = motion ? "v, v" : "v, v, v, v"
        let shader = ShaderInput.wgsl("""
            struct Output {
                @location(0) a: vec4f, @location(1) b: vec4f, \(outputs)
            }
            @vertex fn vs(@location(0) p: vec3f) -> @builtin(position) vec4f { return vec4f(p, 1); }
            @fragment fn fs(@builtin(position) p: vec4f) -> Output {
                let v = vec4f(p.z, 1 - p.z, 0, 0.5);
                return Output(\(values));
            }
            """)
        let vertex = try compiler.compileRenderStage(shader, entryPoint: "vs", to: .msl)
        let fragment = try compiler.compileRenderStage(shader, entryPoint: "fs", to: .msl)
        let layout = VertexBufferLayout(stride: 12, attributes: [.init(location: 0, offset: 0, format: .float32x3)])
        func pipeline(blended: Bool) async throws -> RenderPipeline {
            let blend = RenderBlendState(color: .init(sourceFactor: .sourceAlpha, destinationFactor: .oneMinusSourceAlpha))
            let color = RenderColorState(blend: blended ? blend : nil)
            let target = RenderColorTarget(format: .rgba16Float, colorState: color)
            return try await device.createRenderPipeline(
                vertex: vertex, fragment: fragment, colorFormat: .rgba16Float, vertexBuffers: [layout],
                depthState: .init(format: hasStencil ? .depth32FloatStencil8 : .depth32Float, writeEnabled: !blended),
                colorState: color, additionalColorTargets: motion
                    ? [1: .init(format: .bgra8Unorm, colorState: color)]
                    : [1: target, 2: target, 3: target])
        }
        let solid = try await pipeline(blended: false)
        let transparent = try await pipeline(blended: true)
        let vertices = try await device.createBuffer(.init(size: 144, usage: [.vertex, .copyDestination]))
        let indices = try await device.createBuffer(.init(size: 12, usage: [.index, .copyDestination]))
        var positions: [Float] = []
        for z: Float in [0.75, 0.25, 0.5, 0.875] {
            positions += [-1, -1, z, 3, -1, z, -1, 3, z]
        }
        _ = try await device.submitCommands([
            .write(buffer: vertices, offset: 0, words: positions.map(\.bitPattern)),
            .write(buffer: indices, offset: 0, words: [0, 1, 2]),
        ]).wait()

        func capture(grouped: Bool) async throws -> [[UInt32]] {
            let color = TextureDescriptor(width: 1, height: 1, format: .rgba16Float, usage: [.renderAttachment, .copySource])
            let target = try await device.createTexture(color)
            var colors: [UInt32: ResourceID] = [:]
            if motion {
                colors[1] = try await device.createTexture(.init(width: 1, height: 1, format: .bgra8Unorm,
                                                                  usage: [.renderAttachment, .copySource]))
            } else {
                for i: UInt32 in 1...3 { colors[i] = try await device.createTexture(color) }
            }
            let depth = try await device.createTexture(.init(width: 1, height: 1, format: hasStencil ? .depth32FloatStencil8 : .depth32Float,
                                                             usage: [.renderAttachment, .copySource]))
            let copy = try await device.createBuffer(.init(size: 8, usage: [.copyDestination, .mapRead]))
            var commands: [BufferCommand] = []
            for i: Int32 in 0...3 {
                let load: RenderColorLoadAction = i == 0 ? .clear(.transparentBlack) : .load
                commands.append(.renderIndexed(
                    pipeline: i == 0 ? solid : transparent, target: target, colorLoad: load,
                    indexBuffer: .init(buffer: indices, format: .uint32), draw: .init(indexCount: 3, baseVertex: i * 3),
                    vertexBuffers: [.init(buffer: vertices)],
                    depth: .init(texture: depth, loadAction: i == 0 ? .clear(1) : .load,
                                 stencil: hasStencil ? .init(loadAction: i == 0 ? .clear(0) : .load) : nil),
                    additionalColors: colors.mapValues { .init(texture: $0, loadAction: load) }))
            }
            for texture in [target] + colors.keys.sorted().compactMap({ colors[$0] }) {
                commands.append(.copyTextureToBuffer(source: texture, destination: copy, bytesPerRow: 256))
                commands.append(.read(buffer: copy, byteCount: motion && texture != target ? 4 : 8))
            }
            commands.append(.copyTextureToBuffer(source: depth, destination: copy, bytesPerRow: 256, aspect: .depthOnly))
            commands.append(.read(buffer: copy, byteCount: 4))
            let flags: MetalIndexedDrawGrouping = [.color, .depthStencil, .multipleColorAttachments]
            let groups = Dictionary(uniqueKeysWithValues: (0..<4).map { ($0, flags) })
            return try await MetalIndexedDrawGrouping.$commands.withValue(grouped ? groups : [:]) {
                try await device.submitCommands(commands).wait()
            }
        }
        let reference = try await capture(grouped: false)
        let grouped = try await capture(grouped: true)
        try #require(grouped.count == (motion ? 3 : 5))
        #expect(grouped == reference)
        #expect(grouped.last == [Float(0.75).bitPattern])
        // The middle two draws blend in order. The last lies behind the solid one.
        for color in grouped.prefix(motion ? 1 : 4) { #expect(color.first == 0x38003800) }
        await device.close()
    } catch {
        await device.close()
        throw error
    }
}
#endif
