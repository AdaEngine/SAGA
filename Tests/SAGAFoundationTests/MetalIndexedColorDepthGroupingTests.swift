#if canImport(Metal)
import SAGACore
import SAGACompiler
@_spi(IndexedDrawGrouping) import SAGAMetal
import SAGAShaderIR
import SAGATypes
import Testing

@Test(arguments: [TextureFormat.bgra8Unorm, .rgba8Unorm],
      [TextureFormat.depth32Float, .depth32FloatStencil8])
func groupedMetalIndexedColorAndDepthMatchSeparatePasses(colorFormat: TextureFormat, depthFormat: TextureFormat) async throws {
    let device = try await Device.make(backend: MetalBackend.makeDevice())
    do {
        let compiler = IndependentShaderCompiler()
        let shader = ShaderInput.wgsl("""
            @vertex fn vertexMain(@location(0) p: vec3f) -> @builtin(position) vec4f { return vec4f(p, 1); }
            @fragment fn fragmentMain(@builtin(position) p: vec4f) -> @location(0) vec4f {
                if p.z < 0.5 { return vec4f(1, 0, 0, 1); }
                return vec4f(0, 1, 0, 1);
            }
            """)
        let vertex = try compiler.compileRenderStage(shader, entryPoint: "vertexMain", to: .msl)
        let fragment = try compiler.compileRenderStage(shader, entryPoint: "fragmentMain", to: .msl)
        let layout = VertexBufferLayout(stride: 12, attributes: [.init(location: 0, offset: 0, format: .float32x3)])
        let pipeline = try await device.createRenderPipeline(
            vertex: vertex, fragment: fragment, colorFormat: colorFormat, vertexBuffers: [layout],
            depthState: .init(format: depthFormat)
        )
        let positions: [Float] = [
            -1, -1, 0.25, 3, -1, 0.25, -1, 3, 0.25,
            -1, -1, 0.75, 3, -1, 0.75, -1, 3, 0.75,
            -1, -1, 0.5, 3, -1, 0.5, -1, 3, 0.5,
        ]
        let vertices = try await device.createBuffer(.init(size: 108, usage: [.vertex, .copyDestination]))
        let indices = try await device.createBuffer(.init(size: 12, usage: [.index, .copyDestination]))
        _ = try await device.submitCommands([
            .write(buffer: vertices, offset: 0, words: positions.map(\.bitPattern)),
            .write(buffer: indices, offset: 0, words: [0, 1, 2]),
        ]).wait()

        let hasStencil = depthFormat == .depth32FloatStencil8
        let red: UInt32 = colorFormat == .rgba8Unorm ? 0xff0000ff : 0xffff0000
        let blue: UInt32 = colorFormat == .rgba8Unorm ? 0xffff0000 : 0xff0000ff
        let green: UInt32 = 0xff00ff00
        let row: UInt64 = 256
        let byteCount: UInt64 = 7 * row + 8 * 4
        let lastPixel = Int(byteCount / 4) - 1
        func render(grouped: Bool) async throws -> [[UInt32]] {
            let target = try await device.createTexture(.init(width: 8, height: 8, format: colorFormat,
                usage: [.renderAttachment, .copySource]))
            let other = try await device.createTexture(.init(width: 8, height: 8, format: colorFormat,
                usage: [.renderAttachment, .copySource]))
            let depth = try await device.createTexture(.init(width: 8, height: 8, format: depthFormat,
                usage: [.renderAttachment, .copySource]))
            let copy = try await device.createBuffer(.init(size: byteCount, usage: [.copyDestination, .mapRead]))
            let clearBlue = RenderColorLoadAction.clear(.init(red: 0, green: 0, blue: 1, alpha: 1))
            let left = RenderRasterState(scissor: .init(x: 0, y: 0, width: 4, height: 8))
            let right = RenderRasterState(scissor: .init(x: 4, y: 0, width: 4, height: 8))
            func draw(base: Int32, color: ResourceID? = nil, load: RenderColorLoadAction = .load,
                      depthLoad: RenderDepthAttachment.LoadAction = .load,
                      stencil: RenderStencilAttachmentState.LoadAction = .load,
                      raster: RenderRasterState = .init()) -> BufferCommand {
                .renderIndexed(pipeline: pipeline, target: color ?? target, colorLoad: load,
                    indexBuffer: .init(buffer: indices, format: .uint32), draw: .init(indexCount: 3, baseVertex: base),
                    vertexBuffers: [.init(buffer: vertices)],
                    depth: .init(texture: depth, loadAction: depthLoad, stencil: hasStencil ? .init(loadAction: stencil) : nil),
                    raster: raster)
            }
            var commands: [BufferCommand] = [
                draw(base: 0, load: clearBlue, depthLoad: .clear(1), stencil: .clear(7), raster: left),
                draw(base: 3),
                .copyTextureToBuffer(source: target, destination: copy, bytesPerRow: UInt32(row)),
                .read(buffer: copy, byteCount: byteCount),
                draw(base: 3),
                draw(base: 3, load: clearBlue),
                draw(base: 6, raster: right),
                .copyTextureToBuffer(source: target, destination: copy, bytesPerRow: UInt32(row)),
                .read(buffer: copy, byteCount: byteCount),
                draw(base: 3, depthLoad: .clear(0.625)),
                draw(base: 6, raster: left),
                draw(base: 3, color: other),
                draw(base: 0, color: other, raster: right),
            ]
            if hasStencil {
                commands += [
                    draw(base: 3, color: other, stencil: .clear(23)),
                    draw(base: 0, color: other, raster: left),
                ]
            }
            commands += [
                .copyTextureToBuffer(source: target, destination: copy, bytesPerRow: UInt32(row)),
                .read(buffer: copy, byteCount: byteCount),
                .copyTextureToBuffer(source: other, destination: copy, bytesPerRow: UInt32(row)),
                .read(buffer: copy, byteCount: byteCount),
                .copyTextureToBuffer(source: depth, destination: copy, bytesPerRow: UInt32(row), aspect: .depthOnly),
                .read(buffer: copy, byteCount: byteCount),
            ]
            if hasStencil {
                commands += [
                    .copyTextureToBuffer(source: depth, destination: copy, bytesPerRow: UInt32(row), aspect: .stencilOnly),
                    .read(buffer: copy, byteCount: byteCount),
                ]
            }
            let groups = Dictionary(uniqueKeysWithValues: commands.indices.compactMap { index in
                if case .renderIndexed = commands[index] { return (index, MetalIndexedDrawGrouping([.color, .depthStencil])) }
                return nil
            })
            return try await MetalIndexedDrawGrouping.$commands.withValue(grouped ? groups : [:]) {
                try await device.submitCommands(commands).wait()
            }
        }

        let reference = try await render(grouped: false)
        let grouped = try await render(grouped: true)
        try #require(grouped.count == (hasStencil ? 6 : 5))
        #expect(grouped == reference)
        #expect(grouped[0].first == red)
        #expect(grouped[0][lastPixel] == green)
        #expect(grouped[1].first == blue, "A color clear must leave depth intact.")
        #expect(grouped[1][lastPixel] == green)
        #expect(grouped[2].first == green, "The depth clear must admit the nearer draw on the left.")
        #expect(grouped[3][lastPixel] == red, "The other attachment must receive its own draws.")
        #expect(grouped[4].first == Float(hasStencil ? 0.25 : 0.5).bitPattern)
        #expect(grouped[4][lastPixel] == Float(0.25).bitPattern)
        if hasStencil { #expect(grouped[5].first == 0x17171717) }
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}
#endif
