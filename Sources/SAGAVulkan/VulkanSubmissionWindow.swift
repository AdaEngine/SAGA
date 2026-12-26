import SAGATypes
#if os(Windows)
import WinSDK
#endif

/// Resources pinned by native submissions that have not yet retired. SAGACore holds the actual
/// lifetime pins, including the underlying resources of views, until the backend returns.
struct VulkanSubmissionWindow {
    static var requested: Bool {
        #if os(Windows)
        var value = [UInt16](repeating: 0, count: 2)
        let length = "SAGA_VULKAN_PIPELINING".withCString(encodedAs: UTF16.self) {
            GetEnvironmentVariableW($0, &value, UInt32(value.count))
        }
        return length == 1 && value[0] == 0x31
        #else
        false
        #endif
    }

    // Keep a small bound on simultaneously live command pools, staging allocations and fence waits.
    static let limit = 4
    private var pins: [UInt64: [ResourceID]] = [:]
    var isFull: Bool { pins.count >= Self.limit }

    mutating func submitted(fence: UInt64, resources: [ResourceID]) {
        precondition(!isFull && pins[fence] == nil)
        pins[fence] = resources
    }

    mutating func retired(fence: UInt64) {
        let removed = pins.removeValue(forKey: fence)
        precondition(removed != nil)
    }

    /// Upload-only jobs may write coherent memory directly only when no earlier batch can
    /// still read or write it. Buffers have dedicated allocations and pinned IDs cannot be reused.
    /// One conflict routes the *entire* list through staging, preserving overlapping writes.
    func canMapUploads(_ list: CommandList) -> Bool {
        let commands = list.legacyCommands
        return !commands.isEmpty && commands.count == list.count && commands.allSatisfy {
            guard case .writeBytes(let id, _, _, _, _) = $0 else { return false }
            return !pins.values.contains { $0.contains(id) }
        }
    }
}
