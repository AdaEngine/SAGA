import assert from "node:assert/strict";
import { test } from "node:test";
import { openWebGPU } from "./webgpu.mjs";

test("deferred presentation can attach the engine canvas after opening the host", async () => {
    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4 };
    const device = {
        createTexture() { return { destroy() {} }; },
        features: new Set(), limits: { maxSampledTexturesPerShaderStage: 16 }, lost: new Promise(() => {}),
        pushErrorScope() {}, async popErrorScope() { return null; },
        createShaderModule() {}, async createRenderPipelineAsync() {}, destroy() {},
    };
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
        gpu: { requestAdapter: async () => ({
            info: { isFallbackAdapter: false }, features: new Set(), limits: { maxSampledTexturesPerShaderStage: 32 },
            requestDevice: async () => device,
        }) },
    } });
    const headless = await openWebGPU(null);
    const deferred = await openWebGPU(null, { deferCanvas: true });
    let calls = 0;
    const context = {};
    const canvas = { getContext: name => { assert.equal(name, "webgpu"); calls++; return context; } };
    try {
        assert.equal(headless.maxSampledTexturesPerShaderStage, 16);
        assert.equal(headless.supportsPresentation, false);
        assert.equal(deferred.supportsPresentation, true);
        assert.throws(() => deferred.attachCanvas({ getContext: () => null }), /cannot supply/);
        deferred.attachCanvas(canvas);
        deferred.attachCanvas(canvas);
        assert.equal(calls, 1);
        assert.equal(deferred.metrics().surfaceSize, null);
        const nextCanvas = { getContext: () => ({}) };
        assert.equal(deferred.detachCanvas(nextCanvas), false);
        assert.throws(() => deferred.attachCanvas(nextCanvas), /already has/);
        const pending = assert.rejects(deferred.captureNextFrame(), /detached/);
        assert.equal(deferred.detachCanvas(canvas), true);
        await pending;
        assert.equal(deferred.detachCanvas(canvas), false);
        await assert.rejects(deferred.captureNextFrame(), /No open/);
        deferred.attachCanvas(nextCanvas);
        assert.equal(deferred.detachCanvas(canvas), false);
        assert.equal(deferred.metrics().surfaceSize, null);
    } finally {
        headless.close();
        deferred.close();
        delete globalThis.navigator;
        delete globalThis.GPUTextureUsage;
    }
});


test("invalid device limits reject and release the created device", async () => {
    let destroyed = 0;
    const device = { limits: {}, destroy() { destroyed++; } };
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: { gpu: {
        requestAdapter: async () => ({ info: {}, features: new Set(), limits: { maxSampledTexturesPerShaderStage: 32 },
            requestDevice: async () => device }),
    } } });
    try {
        await assert.rejects(openWebGPU(null), /Invalid WebGPU device sampled texture limit/);
        assert.equal(destroyed, 1);
    } finally { delete globalThis.navigator; }
});

test("render grouping follows attachment, load/store and per-draw boundaries", async () => {
    const { compatibleWebRenderDraws } = await import("./webgpu.mjs");
    const pipeline = {}, texture = {}, depthTexture = {};
    const color = { target: { texture, mipLevel: 0 }, loadOp: "load", storeOp: "store" };
    const depth = { texture: depthTexture, mipLevel: 0, depthLoadOp: "load", depthStoreOp: "store" };
    const next = { type: "render", pipeline, colors: [color], depth, count: 3, instanceCount: 1,
        bindings: new Map(), vertexBuffers: [{ slot: 0 }], immediates: [] };
    const first = { ...next, colors: [{ ...color, loadOp: "clear" }], depth: { ...depth, depthLoadOp: "clear" } };
    assert.equal(compatibleWebRenderDraws(first, next), true);
    for (const changed of [
        { ...next, viewport: [0, 0, 32, 32, 0, 1] },
        { ...next, occlusion: { index: 0 } },
        { ...next, pipeline: {} },
        { ...next, indirect: {} },
        { ...next, unsafePassBindings: true },
        { ...next, vertexBuffers: [] },
        { ...next, colors: [{ ...color, loadOp: "clear" }] },
        { ...next, colors: [{ ...color, storeOp: "discard" }] },
        { ...next, colors: [{ ...color, resolve: { texture: {} } }] },
        { ...next, colors: [{ ...color, target: { texture, mipLevel: 1 } }] },
        { ...next, depth: { ...depth, depthReadOnly: true } },
    ]) assert.equal(compatibleWebRenderDraws(first, changed), false);
    assert.equal(compatibleWebRenderDraws({ ...first, depth: { ...first.depth, depthStoreOp: "discard" } }, next), false);
});

test("a bounded retirements group shares a real fence and flushes without a later submission", async () => {
    const { groupSubmissionRetirements } = await import("./webgpu.mjs");
    const scheduled = [];
    let callCount = 0, finish;
    const queue = { onSubmittedWorkDone() {
        callCount++;
        return new Promise(resolve => { finish = resolve; });
    } };
    const { include } = groupSubmissionRetirements(queue, callback => scheduled.push(callback), 2);
    const first = include(), second = include();
    assert.equal(first, second);
    assert.equal(callCount, 1);
    let done = false;
    first.then(() => { done = true; });
    await Promise.resolve();
    assert.equal(done, false);
    scheduled.shift()();
    assert.equal(callCount, 1);
    finish();
    await first;
    assert.equal(done, true);
    const last = include();
    scheduled.shift()();
    assert.equal(callCount, 2);
    finish();
    await last;
});

test("GPU-only acknowledgements leave staging alive until retirement, including failed validation", async () => {
    let scopeDepth = 0, waits = 0, stagingDestroyed = 0, complete, failNextPop = false;
    const fence = new Promise(resolve => { complete = resolve; });
    const device = {
        queue: { onSubmittedWorkDone() { waits++; return fence; }, submit() {} },
        createCommandEncoder: () => ({ copyBufferToBuffer() {}, finish() {} }),
        createBuffer({ size, mappedAtCreation }) {
            return {
                size, getMappedRange: () => new ArrayBuffer(size), unmap() {},
                destroy() { if (mappedAtCreation) stagingDestroyed++; },
            };
        },
        createTexture() { return { destroy() {} }; },
        features: new Set(), limits: { maxSampledTexturesPerShaderStage: 16 }, lost: new Promise(() => {}),
        pushErrorScope() { scopeDepth++; },
        popErrorScope() {
            scopeDepth--;
            const error = failNextPop ? new GPUValidationError("test scope error") : null;
            failNextPop = false;
            return Promise.resolve(error);
        },
        createShaderModule() {}, async createRenderPipelineAsync() {}, destroy() {},
    };
    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4 };
    globalThis.GPUBufferUsage = { COPY_SRC: 4, INDIRECT: 256 };
    globalThis.GPUValidationError = class GPUValidationError extends Error {};
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
        gpu: { requestAdapter: async () => ({
            info: { isFallbackAdapter: false }, features: new Set(), limits: { maxSampledTexturesPerShaderStage: 32 },
            requestDevice: async () => device,
        }) },
    } });
    function words(...items) {
        const bytes = new Uint8Array(4 * items.length);
        const data = new DataView(bytes.buffer);
        items.forEach((value, index) => data.setUint32(index * 4, value, true));
        return bytes;
    }
    const host = await openWebGPU(null);
    const id = [1, 0, 1, 0], allocation = words(1, ...id, 4, 0, 8, 0);
    const writePacket = words(6, 1, 1, ...id, 0, 0, 1, 42);
    try {
        await host.handle(allocation);
        const acknowledgements = [];
        failNextPop = true;
        const replies = [0, 1].map(index => host.handle(writePacket, () => {
            assert.equal(scopeDepth, 0);
            acknowledgements.push(index);
        }));
        let settled = false;
        const results = Promise.allSettled(replies).then(value => { settled = true; return value; });
        await new Promise(resolve => setTimeout(resolve, 15));
        assert.deepEqual(acknowledgements, [0, 1]);
        assert.equal(waits, 1);
        assert.equal(settled, false);
        assert.equal(stagingDestroyed, 0);
        complete();
        const [failed, succeeded] = await results;
        assert.equal(failed.status, "rejected");
        assert.match(failed.reason.message, /test scope error/);
        assert.deepEqual(succeeded, { status: "fulfilled", value: new Uint8Array(4) });
        assert.equal(stagingDestroyed, 2);

        await host.handle(words(6, 0), () => assert.fail("an explicit fence cannot acknowledge early"));
        assert.equal(waits, 2);
    } finally {
        complete();
        host.close();
        delete globalThis.navigator;
        delete globalThis.GPUTextureUsage;
        delete globalThis.GPUBufferUsage;
        delete globalThis.GPUValidationError;
    }
});

test("pending retirements can share the real presentation fence", async () => {
    const { groupSubmissionRetirements } = await import("./webgpu.mjs");
    const tasks = [];
    let privateWaits = 0, finishPresent;
    const gpu = { onSubmittedWorkDone() { privateWaits++; return Promise.resolve(); } };
    const batches = groupSubmissionRetirements(gpu, task => tasks.push(task), 8);
    const commandRetirement = batches.include();
    const presentationFence = new Promise(resolve => { finishPresent = resolve; });
    batches.followFence(presentationFence);
    tasks.shift()();
    assert.equal(privateWaits, 0, "a queued present supplies the pending group's fence");
    let completed = false;
    commandRetirement.then(() => { completed = true; });
    await Promise.resolve();
    assert.equal(completed, false);
    finishPresent();
    await commandRetirement;
    assert.equal(completed, true);
});
