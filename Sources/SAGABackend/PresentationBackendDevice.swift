import SAGATypes

/// Optional presentation to the backend's attached surface.
public protocol PresentationBackendDevice: RenderBackendDevice {
    /// Fixed when the backend is created.
    var supportsPresentation: Bool { get }

    /// Submit the surface copy in queue order and hold the source through GPU completion.
    func present(_ submission: Submission, source: ResourceID) async throws

    /// Surface zero is the default surface. Backends with dynamic surfaces assign nonzero IDs.
    func present(_ submission: Submission, source: ResourceID, surface: UInt32) async throws
}

/// Presentation submits to the same ordered native queue as pipelined command lists.
public protocol PipelinedPresentationBackendDevice: PresentationBackendDevice, PipelinedCommandBackendDevice {
    /// Forwarding backends can opt out when their underlying host only supports serial presentation.
    var supportsPipelinedPresentation: Bool { get }

    /// Returns after retirement. A backend may signal admission after the copy and
    /// present enter the queue, or omit the callback to keep successors behind completion.
    func present(
        _ submission: Submission, source: ResourceID, surface: UInt32, onSubmitted: @escaping @Sendable () -> Void
    ) async throws
}

extension PipelinedPresentationBackendDevice {
    public var supportsPipelinedPresentation: Bool { true }
}

extension PresentationBackendDevice {
    public func present(_ submission: Submission, source: ResourceID, surface: UInt32) async throws {
        guard surface == 0 else { throw GPUError.unsupported("Backend does not have the requested surface") }
        try await present(submission, source: source)
    }
}
