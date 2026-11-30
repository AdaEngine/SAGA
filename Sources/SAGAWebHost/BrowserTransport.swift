/// Carries opcode packets to the JavaScript WebGPU host and returns its reply bytes.
public protocol BrowserTransport: Sendable {
    func send(_ bytes: [UInt8]) async throws -> [UInt8]
    /// The optional acknowledgement precedes return. Return still means GPU retirement.
    func send(_ bytes: [UInt8], onSubmitted: @escaping @Sendable () -> Void) async throws -> [UInt8]
}

extension BrowserTransport {
    public func send(_ bytes: [UInt8], onSubmitted: @escaping @Sendable () -> Void) async throws -> [UInt8] {
        try await send(bytes)
    }
}

/// Largest request or reply, in bytes, that a transport must carry.
package let browserPacketLimit = 16 * 1024 * 1024
