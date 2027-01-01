import SAGATypes
#if os(Windows)
import WinSDK
#endif

/// Resources pinned by native submissions that have not yet retired. SAGACore holds the actual
/// lifetime pins, including the underlying resources of views, until the backend returns.
struct VulkanSubmissionWindow {
    static func requested(presentable: Bool) -> Bool {
        #if os(Windows)
        var value = [UInt16](repeating: 0, count: 2)
        let length = "SAGA_VULKAN_PIPELINING".withCString(encodedAs: UTF16.self) {
            GetEnvironmentVariableW($0, &value, UInt32(value.count))
        }
        // Windows rendering normally overlaps recording with GPU execution.
        // Keep compute-only devices serial by default and honor an explicit 0 or 1.
        return length == 0 ? presentable : length == 1 && value[0] == 0x31
        #else
        false
        #endif
    }

    // At most four command batches plus one presentation copy. The copy pins its
    // source just like a command list but leaves room to prepare the next frame.
    static let limit = 4
    private var pins: [UInt64: [ResourceID]] = [:]
    private(set) var presenting: UInt64?
    var isFull: Bool { pins.count >= Self.limit + (presenting == nil ? 0 : 1) }

    mutating func submitted(fence: UInt64, resources: [ResourceID], presentation: Bool = false) {
        precondition(pins[fence] == nil)
        if presentation {
            precondition(presenting == nil)
            presenting = fence
        } else {
            precondition(!isFull)
        }
        pins[fence] = resources
    }

    mutating func retired(fence: UInt64) {
        if presenting == fence { presenting = nil }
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
