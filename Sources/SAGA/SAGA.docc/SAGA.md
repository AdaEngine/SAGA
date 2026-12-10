# ``SAGA``

Compile shaders and submit GPU work from Swift on Metal, Vulkan, Direct3D 12, and browser WebGPU.

## Overview

SAGA provides a backend-neutral device and command API, with a separate shader
compiler and explicit GPU backends. A device owns its resources and validates
work before handing it to the backend. Await a submission ticket to observe
completion, and close the device when its owner shuts down.

Configure sampler addressing independently for U, V and W coordinates.
`SamplerDescriptor` also accepts `lodMinClamp` and `lodMaxClamp` to constrain
the selected mip level; their defaults are 0 and 32, respectively. The device
rejects non-finite values, negative minimums and inverted ranges.
Set `maxAnisotropy` above 1 to request anisotropic filtering; minification,
magnification and mipmap filters must all be linear in that case. The default
is 1, and the backend clamps larger values to its supported maximum.

Buffer-to-texture and texture-to-buffer copies can span multiple layers of a
2D texture array. Each layer occupies a full image stride in the buffer; the
last layer needs only the bytes covered by the copied rows. Set `rowsPerImage`
to add padding between images; for compressed formats the value counts block
rows. When omitted, images are packed using the copied height in block rows.
Use `copyTextureRegionToBuffer` to read a rectangular region rather than a
whole mip level, including selected array layers or 3D slices.
Texture-to-texture copies may cross dimensions, such as between 2D array
layers and 3D slices, when the source and destination regions are valid.
Vulkan supports texture-to-texture copies between uncompressed color textures
of the same dimension.
Copies between disjoint slices of the same 3D mip are supported; the browser
backend uses an intermediate texture when its WebGPU implementation rejects
copying a 3D mip to itself.

Vertex buffer layouts may contain empty slots. Bind the active slots using
`VertexBufferBinding.slot` when a binding's slot differs from its position in
the bindings array. Additional unused slots within the device limit are valid
and do not affect vertex fetch limits.

Use the `SAGACompiler` module to translate supported WGSL, GLSL, and SPIR-V
programs. Choose `SAGAMetal` for native Metal or `SAGAWebGPU` for an injected
browser WebGPU host. The compiler reflects the entry point and bindings that the
runtime uses to create a pipeline.

On Windows Vulkan, request the latest completed frame at refresh with
`VulkanDevice.attachSurface(_:prefersLatestFrame:onPresentationRetryChanged:)`.
With `prefersLatestFrame` enabled, SAGA prefers FIFO Latest Ready when both the
device and the Win32 surface support it. Otherwise it selects mailbox if the
surface supports mailbox, or FIFO. The returned `usesMailbox` flag identifies
mailbox so the caller can pace frame production for that mode.

For uncapped Win32 presentation, call
`VulkanDevice.attachUncappedSurface(_:onPresentationRetryChanged:)`. Its
`usesImmediate` result reports whether the surface accepted immediate
presentation. Otherwise the surface uses FIFO.

On Windows, `SAGAD3D12` renders directly through Direct3D 12. Compile shader stages
to `.hlsl` and supply a matching `dxcompiler.dll` and `dxil.dll` through the
application's DLL path or `SAGA_DXC_DIRECTORIES`. Use
`D3D12Backend.makePresentableDevice()` to create a backend before opening windows.
Call `addSurface(windowHandle:)` with each valid `HWND` and pass the returned ID to
`Device.present(_:surface:)`. The texture must be a single-sampled RGBA8 or BGRA8
copy source. Await the last presentation ticket before calling `removeSurface(_:)`
and keep the native window alive until the surface has been detached.

Direct3D 12 graphics pipelines support contiguous color attachments and vertex-only
depth passes. Resolve is supported on the first color attachment. Keep additional
color attachments single-sampled or store them without resolve.
The backend adds shader-visible descriptor heap pages within a command list as needed
and keeps each bound page alive through GPU completion.

On Metal, submit a `BufferCommand.native(NativePass(...))` to record commands that use
platform APIs. Declare every SAGA buffer and texture in the pass's `uses`, then downcast the
body's context to `SAGAMetal.MetalNativePassContext`. The context looks up declared resources
and supplies the Metal command buffer for recording. End your encoders before returning.
SAGA submits the command buffer and retains the resources until the work completes.
Register an `addCommittedHandler` on the context for platform work that must follow Metal
submission, such as ending a compositor frame. Encoding failures leave this handler uncalled.
Use `NativePass.onMainActor` when the recording body itself owns main-actor platform state.
Metal runs the body and its commit callbacks on that actor.

Metal devices with the `rasterizationRateMap` feature can render into the physical
extent of a variable-rate map. For multi-layer maps, compile the WGSL vertex entry with
`compileMetalRasterizedVertexStage` for the selected layer, then pass a
`MetalRasterizationRateBinding` with that same layer in the draw's raster state.
Use 2D array textures sized to cover each layer's physical extent. For a single-layer map,
bind the map to a regular 2D attachment and use the ordinary vertex stage. Render targets are single-sample.

`IndependentShaderCompiler.compileMetalRenderStage` accepts an explicit per-stage
sampled-texture ceiling for MSL render output. For vertex pulling, use the
`compileMetalVertexStage` overload with `vertexBuffers` and `maxSampledTextures`.
The compiler checks the ceiling and allocates sampled texture indices within it,
without moving Metal's existing storage-texture slots. The ceiling cannot exceed
SAGA's existing 24-slot layout; this is not support for 32 textures. The caller
must establish a device-supported value: neither overload negotiates limits or
validates the ceiling at runtime. Use compatible limits for both stages.

For browser WebGPU, the host must report the created device's positive
`maxSampledTexturesPerShaderStage` through `WebHostParameters`. The value is
available in `DeviceCapabilities`; an unknown limit on other backends is `nil`.
Reporting this capability does not yet enforce it during pipeline creation.

For native shader translation, `WGSLSourceProfile.nagaNative` enables selected
compatibility behavior of the pinned Naga frontend, including its fallback
from abstract integers to `u32` or `f32` when `i32` cannot represent a value.
Browser WebGPU compilation keeps the stricter WGSL concretization rule.

Native compute shaders can use the `wgpu_cooperative_matrix` WGSL extension.
For Metal execution, request the `cooperativeMatrix` device feature and use
complete 32-lane subgroups. Inspect `device.capabilities.cooperativeMatrixProperties`
for the supported input, accumulator and matrix dimensions. Metal supports 8×8 tiles and rectangular 8×16,
16×8 and 16×16 matrices made from those tiles, including f16 inputs with an
f32 accumulator. HLSL supports these shapes using wave operations and supports
f16 loads and stores with f32 accumulation. The compiler also emits native WGSL, GLSL with KHR
cooperative matrices, and SPIR-V for supported combinations.
Browser WebGPU compilation rejects this native extension.

Check `device.capabilities.features` for `rayQuery` before using the native Metal
ray-query path. On supported devices, `createAccelerationStructure` allocates
a bottom-level resource and `buildAccelerationStructure` builds it from a
float32 triangle vertex buffer, optionally indexed by 16- or 32-bit indices.
Out-of-range indices turn their triangle into a degenerate triangle. A top-level resource holds instances
of bottom-level structures, with an affine transform, mask and instance ID. Await
the submission before using the build result, and destroy the resources when
finished. Native Metal compute pipelines can bind a top-level structure to a WGSL
`acceleration_structure` for ray queries. This path accepts opacity, face and
geometry culling, and terminate-on-first-hit flags as literals or dynamic
values. Invalid flag combinations do not initialize the query. Vertex return is not supported. Browser WebGPU
does not provide this native API.

Check `renderRayQuery` separately before binding a top-level structure from an
MSL fragment shader in a vertex/fragment render pipeline. Render commands supply
these structures in their `textures` binding map. Metal keeps the referenced
bottom-level structures resident for the draw.

The compiler can also translate supported ray queries to HLSL and Vulkan GLSL;
the GLSL output requires `GL_EXT_ray_query` and primitive-culling support.
Vertex-position return in GLSL additionally requires
`GL_EXT_ray_tracing_position_fetch`.

For native mesh pipelines, `IndependentShaderCompiler.compileTaskStage` and
`compileMeshStage` translate supported WGSL entry points to MSL, HLSL and GLSL.
The HLSL profile includes subgroups, workgroup memory, texture resources and
binding arrays in both stages. The GLSL profile uses `GL_EXT_mesh_shader`, including task payloads, uniform and
storage buffers, textures, samplers, binding arrays, workgroup memory and subgroup
operations in both stages. Runtime-sized binding arrays require supplied lengths;
task, mesh and fragment stages from the same module share their buffer and
texture-unit allocation. If a module has both vertex and mesh entry points,
select `GLSLRenderPipelineFamily.vertex` or `.mesh` when compiling its fragment
stage, and use the same family for a linked vertex stage.
Additional resource shapes remain unsupported. Metal supports an
optional task stage, uniform and storage buffers
(including runtime-sized arrays), sampled textures and samplers, task/mesh
binding arrays, workgroup memory,
per-vertex and per-primitive varyings, including sample interpolation, direct and indirect draws, multiple color
targets, primitive culling, depth/stencil and multisampling with resolve. Fragment depth and sample
mask outputs, viewport and scissor, culling, timestamp and occlusion queries are
supported. Task, mesh and fragment stages can bind buffers, sampled textures,
samplers and 1D, 2D, 2D-array and 3D storage textures, including binding arrays.
Texture atomic operations require the corresponding device features. Task and mesh numeric
types and 64-bit atomics are reflected and checked against device features before pipeline
allocation. Metal also checks each stage's estimated threadgroup allocation against its
device limit; native compilation can add overhead. Subgroup operations require the device feature.
Metal task shaders bound their generated mesh grid to the device-family limits. Standalone MSL
defaults to the pinned wgpu baseline of 1024 and can override `SAGA_MESH_GRID_LIMIT` at compilation.
Direct and indirect mesh draws use the device's separate task or mesh dispatch limits,
including the total workgroup count.
Metal task payloads support validated nested structures, fixed arrays and 16-, 32- and
64-bit numeric scalars and vectors, including tightly packed 16- and 32-bit `vec3` followed by a scalar.
Task and mesh payloads are linked by byte size, as in wgpu. Metal generation preserves
supported explicit `@align` and `@size` padding; unrepresentable array strides are rejected.
Pipeline creation also checks task and mesh workgroup invocation limits, task payload size,
and mesh output vertex and primitive counts against device capabilities.
Explicit `@per_primitive` fragment inputs are translated to MSL, HLSL and
GLSL; the GLSL output requires `GL_EXT_mesh_shader`. Metal mesh pipelines check
that these inputs match primitive outputs.
Storage textures require device features appropriate to their format and access
mode. Additional resource shapes and interpolation modes remain unsupported for
this runtime profile.

## Topics

### Essentials

- <doc:RunningComputeOnMetal>

### Device API

- ``GPUDevice``
- ``GPUBufferDescriptor``
- ``GPUBackendDevice``
