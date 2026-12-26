import SAGATypes

/// Optional trusted command SPI. Existing browser hosts remain valid without implementing it.
/// Results contain one snapshot per read command, in command order, after real GPU completion.
public protocol CommandBackendDevice: BackendDevice {
    func submitCommands(_ submission: Submission, commands: [BufferCommand]) async throws -> [[UInt32]]
    /// Runs a recorded list. Backends that read the compact records natively override this.
    func submitCommandList(_ submission: Submission, list: CommandList) async throws -> [[UInt32]]
}

extension CommandBackendDevice {
    public func submitCommandList(_ submission: Submission, list: CommandList) async throws -> [[UInt32]] {
        try await submitCommands(submission, commands: list.expandedCommands())
    }
}

/// A single ordered native queue can accept another list before the previous list retires.
public protocol PipelinedCommandBackendDevice: CommandBackendDevice {
    /// Fixed at device creation. Serial mode uses the original retirement-ordered queue.
    var supportsPipelinedCommands: Bool { get }

    /// Calls `onSubmitted` once after the list has been queued in native order. Return still means
    /// real GPU retirement (and delivers any readbacks). On an early error the callback may be omitted.
    func submitCommandList(
        _ submission: Submission, list: CommandList, onSubmitted: @escaping @Sendable () -> Void
    ) async throws -> [[UInt32]]
}

extension PipelinedCommandBackendDevice {
    public var supportsPipelinedCommands: Bool { true }
}

/// Single consumer completion latch. Deadlines end waiting, never imply GPU retirement.
public actor BackendCompletion {
    private var result: Result<Void, GPUError>?
    private var waiter: CheckedContinuation<Void, Error>?
    private var waiting = false

    public init() {}

    public func finish(_ result: Result<Void, GPUError>) {
        guard self.result == nil else { return }
        self.result = result
        waiter?.resume(with: result.mapError { $0 as any Error })
        waiter = nil
    }

    public func wait(timeout: Duration) async throws {
        guard !waiting else { throw GPUError.validation("Completion already has a consumer") }
        waiting = true
        if let result { return try result.get() }
        if timeout <= .zero { finish(.failure(.timeout)); throw GPUError.timeout }
        let timer = Task {
            do { try await Task.sleep(for: timeout) }
            catch { return }
            finish(.failure(.timeout))
        }
        defer { timer.cancel() }
        try await withCheckedThrowingContinuation { waiter = $0 }
    }
}
