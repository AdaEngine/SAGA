#if canImport(Metal)
import SAGABackend
import SAGACore
@testable import SAGAMetal
import SAGATypes
import Testing

@Test func metalAdmitsNextListWithoutOverwritingPendingReadback() async throws {
    let backend = try MetalBackend.makeDevice()
    let pending = BackendCompletion()
    let release = Gate()
    await backend.setRetirementHookForTesting {
        await pending.finish(.success(()))
        await release.wait()
    }
    let device = try await Device.make(backend: backend)
    do {
        let buffer = try await device.createBuffer(.init(size: 4, usage: [.mapRead, .copyDestination]))
        let first = try await device.submitCommands([
            .write(buffer: buffer, offset: 0, words: [1]), .read(buffer: buffer, byteCount: 4)
        ])
        try await pending.wait(timeout: .seconds(5))
        let upload = try await device.submitCommands([
            .writeBytes(buffer: buffer, offset: 0, bytes: [2, 0, 0, 0])
        ])
        let second = try await device.submitCommands([.read(buffer: buffer, byteCount: 4)])
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while await backend.resourceCountsForTesting().batches < 3, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        let queued = await backend.resourceCountsForTesting().batches
        await release.release()
        #expect(queued == 3)
        #expect(try await first.wait() == [[1]])
        _ = try await upload.wait()
        #expect(try await second.wait() == [[2]])
        await device.close()
    } catch {
        await release.release()
        await device.close()
        throw error
    }
}
#endif
