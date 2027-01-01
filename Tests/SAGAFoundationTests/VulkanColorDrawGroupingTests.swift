#if os(Windows) || os(Linux) || os(Android)
import SAGACore
import SAGACompiler
import SAGATypes
@testable import SAGAVulkan
import Testing

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanIndexedRunsKeepGeometryChecksAndPinSharedBindingsOnce() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let source = """
            @group(0) @binding(0) var<uniform> tint: vec4f;
            @vertex fn vs(@location(0) offset: vec2f, @builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
                let corners = array(vec2f(-1, -1), vec2f(0, -1), vec2f(-1, 1), vec2f(0, 1));
                return vec4f(corners[id] + offset, 0, 1);
            }
            @fragment fn fs() -> @location(0) vec4f { return tint; }
            """
        let compiler = IndependentShaderCompiler()
        let pipeline = try await device.createRenderPipeline(
            vertex: compiler.compileRenderStage(.wgsl(source), entryPoint: "vs", to: .spirv),
            fragment: compiler.compileRenderStage(.wgsl(source), entryPoint: "fs", to: .spirv),
            colorFormat: .rgba8Unorm, vertexBuffers: [
                .init(stride: 8, stepMode: .instance, attributes: [.init(location: 0, offset: 0, format: .float32x2)])
            ])
        let color = try await device.createTexture(.init(width: 2, height: 1, format: .rgba8Unorm, usage: [.renderAttachment, .copySource]))
        let readback = try await device.createBuffer(.init(size: 8, usage: [.copyDestination, .mapRead]))
        let indices = try await device.createBuffer(.init(size: 24, usage: [.index, .copyDestination]))
        let left = try await device.createBuffer(.init(size: 8, usage: [.vertex, .copyDestination]))
        let right = try await device.createBuffer(.init(size: 16, usage: [.vertex, .copyDestination]))
        let uniform = try await device.createBuffer(.init(size: 272, usage: [.uniform, .copyDestination]))
        let one = Float(1).bitPattern
        func draw(_ vertex: ResourceID, first: UInt32 = 0, count: UInt32 = 6, offset: UInt64 = 0,
                  slot: UInt32? = nil, raster: RenderRasterState = .init()) -> BufferCommand {
            .renderIndexed(pipeline: pipeline, target: color, colorLoad: .load,
                           indexBuffer: .init(buffer: indices, format: .uint32),
                           draw: .init(indexCount: count, instances: .init(count: 1, first: first)),
                           vertexBuffers: [.init(buffer: vertex, slot: slot)],
                           uniforms: [.init(binding: 0): .init(buffer: uniform, offset: offset, size: 16)], raster: raster)
        }
        let a = draw(left), b = draw(right, first: 1)
        let pair = CommandList([a, b])
        #expect(Set(pair.resources) == Set(a.resources + b.resources))
        #expect(pair.resources.count == a.resources.count + 2, "A repeated indexed draw needs only its index and vertex pins")
        #expect(pair.expandedCommands().count == 2)
        var appended = CommandList()
        appended.append(a)
        appended.append(b)
        #expect(appended.resources == pair.resources)
        #expect(pair.records.last?.followsIndexedDraw == true)
        appended.append(draw(right, slot: 1))
        #expect(appended.records.last?.followsIndexedDraw == false)
        #expect(pair.count == 2 && appended.count == 3)
        let result = try await device.submitCommands([
            .write(buffer: indices, offset: 0, words: [0, 1, 2, 2, 1, 3]),
            .write(buffer: right, offset: 8, words: [one, 0]),
            .write(buffer: uniform, offset: 0, words: [one, 0, 0, one]),
            .write(buffer: uniform, offset: 256, words: [0, one, 0, one]),
            a, b,
            .copyTextureToBuffer(source: color, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 8),
            draw(right, first: 1, offset: 256),
            .copyTextureToBuffer(source: color, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 8),
        ]).wait()
        #expect(result == [[0xff0000ff, 0xff0000ff], [0xff0000ff, 0xff00ff00]])
        // The last vertex buffer of the shared run remains bound. A new
        // material that uses the first buffer again must restore it.
        let changed = CommandList([
            a, b, draw(left, offset: 256),
            .copyTextureToBuffer(source: color, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 8),
        ])
        let expected: [[UInt32]] = [[0xff00ff00, 0xff0000ff]]
        #expect(try await device.submit(changed).wait() == expected)
        #if DEBUG
        #expect(await backend.lastDescriptorSetCapacity == 2)
        #endif
        // Direct backend callers need a separate descriptor allocation for
        // every pass because no trusted device validation accompanied the list.
        let direct = try await backend.submitCommandList(
            .init(sequence: 1, resources: Array(Set(changed.resources))), list: changed)
        #expect(direct == expected)
        #if DEBUG
        #expect(await backend.lastRenderPassCount == 3)
        #expect(await backend.lastDescriptorSetCapacity == 3)
        #endif
        for invalid in [draw(left, first: 1), draw(right, count: 7), draw(left, offset: 512), draw(right, slot: 1),
                        draw(uniform), draw(left, raster: .init(scissor: .init(x: 2, y: 0, width: 1, height: 1)))] {
            await #expect(throws: GPUError.self) { try await device.submitCommands([a, invalid]) }
        }
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanGroupsAdjacentColorDrawsAndEndsThePassBeforeACopy() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let source = """
            @vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(points[index], 0, 1);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(1, 0, 0, 1); }
            """
        let compiler = IndependentShaderCompiler()
        let pipeline = try await device.createRenderPipeline(
            vertex: compiler.compileRenderStage(.wgsl(source), entryPoint: "vs", to: .spirv),
            fragment: compiler.compileRenderStage(.wgsl(source), entryPoint: "fs", to: .spirv),
            colorFormat: .rgba8Unorm
        )
        let target = try await device.createTexture(.init(width: 4, height: 1, format: .rgba8Unorm, usage: [.renderAttachment, .copySource]))
        let readback = try await device.createBuffer(.init(size: 16, usage: [.copyDestination, .mapRead]))
        let blue = RenderClearColor(red: 0, green: 0, blue: 1, alpha: 1)
        let green = RenderClearColor(red: 0, green: 1, blue: 0, alpha: 1)
        let result = try await device.submitCommands([
            .render(pipeline: pipeline, target: target, clear: blue, vertexCount: 0),
            .render(pipeline: pipeline, target: target, colorLoad: .load, vertexCount: 3,
                    raster: .init(scissor: .init(x: 0, y: 0, width: 2, height: 1))),
            .render(pipeline: pipeline, target: target, colorLoad: .load, vertexCount: 3,
                    raster: .init(scissor: .init(x: 2, y: 0, width: 1, height: 1))),
            .copyTextureToBuffer(source: target, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 16),
            .render(pipeline: pipeline, target: target, clear: green, vertexCount: 0),
            .copyTextureToBuffer(source: target, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 16),
        ]).wait()
        #expect(result == [[0xff0000ff, 0xff0000ff, 0xff0000ff, 0xffff0000], Array(repeating: 0xff00ff00, count: 4)])
        #if DEBUG
        #expect(await backend.lastRenderPassCount == 2)
        #expect(await backend.lastImageViewCount == 1)
        #expect(await backend.lastGraphicsPipelineBindCount == 2)
        #endif
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanGroupedIndexBindingsRespectOffsetsFormatsAndEmptyDraws() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let source = """
            @vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(points[index], 0, 1);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(1, 0, 0, 1); }
            """
        let compiler = IndependentShaderCompiler()
        let pipeline = try await device.createRenderPipeline(
            vertex: compiler.compileRenderStage(.wgsl(source), entryPoint: "vs", to: .spirv),
            fragment: compiler.compileRenderStage(.wgsl(source), entryPoint: "fs", to: .spirv),
            colorFormat: .rgba8Unorm)
        let target = try await device.createTexture(.init(width: 4, height: 1, format: .rgba8Unorm, usage: [.renderAttachment, .copySource]))
        let readback = try await device.createBuffer(.init(size: 16, usage: [.copyDestination, .mapRead]))
        let indices = try await device.createBuffer(.init(size: 20, usage: [.index, .copyDestination]))
        func draw(_ x: UInt32, _ offset: UInt64, _ format: IndexFormat, count: UInt32 = 1) -> BufferCommand {
            .renderIndexed(pipeline: pipeline, target: target, colorLoad: .load,
                           indexBuffer: .init(buffer: indices, format: format, offset: offset),
                           draw: .init(indexCount: 3, instances: .init(count: count)),
                           raster: .init(scissor: .init(x: x, y: 0, width: 1, height: 1)))
        }
        let result = try await device.submitCommands([
            .write(buffer: indices, offset: 0, words: [0x0001_0000, 2, 0, 1, 2]),
            .render(pipeline: pipeline, target: target, clear: .transparentBlack, vertexCount: 0),
            draw(0, 0, .uint16), draw(1, 0, .uint16),
            // Offset 8 reads a degenerate triangle with 16-bit indices. Changing the
            // format on the empty draw must not hide the next real index bind.
            draw(2, 8, .uint16), draw(3, 8, .uint32, count: 0), draw(3, 8, .uint32),
            .copyTextureToBuffer(source: target, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 16),
        ]).wait()
        #expect(result == [[0xff0000ff, 0xff0000ff, 0, 0xff0000ff]])
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}

@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanGroupsMatchingGeometryPassesWithoutLosingDepthOrColor() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let shader = """
            fn position(index: u32, z: f32) -> vec4f {
                let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(points[index], z, 1);
            }
            @vertex fn near(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f { return position(index, 0.25); }
            @vertex fn far(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f { return position(index, 0.75); }
            struct Output { @location(0) main: vec4f, @location(1) extra: vec4f, }
            @fragment fn redBlue() -> Output { return Output(vec4f(1, 0, 0, 1), vec4f(0, 0, 1, 1)); }
            @fragment fn green() -> Output { return Output(vec4f(0, 1, 0, 1), vec4f(0, 1, 0, 1)); }
            """
        let compiler = IndependentShaderCompiler()
        func pipeline(_ vertex: String, _ fragment: String) async throws -> RenderPipeline {
            try await device.createRenderPipeline(
                vertex: compiler.compileRenderStage(.wgsl(shader), entryPoint: vertex, to: .spirv),
                fragment: compiler.compileRenderStage(.wgsl(shader), entryPoint: fragment, to: .spirv),
                colorFormat: .rgba8Unorm, depthState: .init(format: .depth32Float, compare: .less, writeEnabled: true),
                additionalColorTargets: [1: .init(format: .rgba8Unorm)])
        }
        let nearPipeline = try await pipeline("near", "redBlue")
        let farPipeline = try await pipeline("far", "green")
        let color = TextureDescriptor(width: 1, height: 1, format: .rgba8Unorm, usage: [.renderAttachment, .copySource])
        let first = try await device.createTexture(color)
        let second = try await device.createTexture(color)
        let depth = try await device.createTexture(.init(width: 1, height: 1, format: .depth32Float, usage: .renderAttachment))
        let readback = try await device.createBuffer(.init(size: 4, usage: [.copyDestination, .mapRead]))
        let result = try await device.submitCommands([
            .render(pipeline: nearPipeline, target: first, clear: .transparentBlack, vertexCount: 3,
                    depth: .init(texture: depth), additionalColors: [1: .init(texture: second, loadAction: .clear(.transparentBlack))]),
            .render(pipeline: farPipeline, target: first, colorLoad: .load, vertexCount: 3,
                    depth: .init(texture: depth, loadAction: .load), additionalColors: [1: .init(texture: second)]),
            .copyTextureToBuffer(source: first, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 4),
            .copyTextureToBuffer(source: second, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 4),
        ]).wait()
        #expect(result == [[0xff0000ff], [0xffff0000]])
        #if DEBUG
        #expect(await backend.lastRenderPassCount == 1)
        #expect(await backend.lastGraphicsPipelineBindCount == 2)
        #endif
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}
@Test(.enabled(if: VulkanBackend.requestAdapter() != nil), .gpuExclusive)
func vulkanRebindsChangedUniformsInsideSharedRenderPass() async throws {
    let backend = try VulkanBackend.makeDevice()
    let device = try await Device.make(backend: backend)
    do {
        let source = """
            @group(0) @binding(0) var<uniform> color: vec4f;
            @vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(points[index], 0, 1);
            }
            @fragment fn fs() -> @location(0) vec4f { return color; }
            """
        let compiler = IndependentShaderCompiler()
        let pipeline = try await device.createRenderPipeline(
            vertex: compiler.compileRenderStage(.wgsl(source), entryPoint: "vs", to: .spirv),
            fragment: compiler.compileRenderStage(.wgsl(source), entryPoint: "fs", to: .spirv),
            colorFormat: .rgba8Unorm
        )
        let target = try await device.createTexture(.init(width: 3, height: 1, format: .rgba8Unorm, usage: [.renderAttachment, .copySource]))
        let readback = try await device.createBuffer(.init(size: 12, usage: [.copyDestination, .mapRead]))
        let red = try await device.createBuffer(.init(size: 16, usage: [.uniform, .copyDestination]))
        let green = try await device.createBuffer(.init(size: 16, usage: [.uniform, .copyDestination]))
        let one = Float(1).bitPattern
        let result = try await device.submitCommands([
            .write(buffer: red, offset: 0, words: [one, 0, 0, one]),
            .write(buffer: green, offset: 0, words: [0, one, 0, one]),
            .render(pipeline: pipeline, target: target, colorLoad: .clear(.transparentBlack), vertexCount: 3,
                    uniforms: [.init(binding: 0): .init(buffer: red)], raster: .init(scissor: .init(x: 0, y: 0, width: 1, height: 1))),
            .render(pipeline: pipeline, target: target, colorLoad: .load, vertexCount: 3,
                    uniforms: [.init(binding: 0): .init(buffer: red)], raster: .init(scissor: .init(x: 1, y: 0, width: 1, height: 1))),
            .render(pipeline: pipeline, target: target, colorLoad: .load, vertexCount: 3,
                    uniforms: [.init(binding: 0): .init(buffer: green)], raster: .init(scissor: .init(x: 2, y: 0, width: 1, height: 1))),
            .copyTextureToBuffer(source: target, destination: readback, bytesPerRow: 256),
            .read(buffer: readback, byteCount: 12),
        ]).wait()
        #expect(result == [[0xff0000ff, 0xff0000ff, 0xff00ff00]])
        #if DEBUG
        #expect(await backend.lastGraphicsPipelineBindCount == 1)
        #endif
    } catch {
        await device.close()
        throw error
    }
    await device.close()
}
#endif
