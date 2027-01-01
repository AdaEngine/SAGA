import SAGATypes
@testable import SAGAVulkan
import Testing

@Test func submissionWindowChecksAllWritesBeforeMappingAnyBuffer() {
    var window = VulkanSubmissionWindow()
    let a = ResourceID(device: 1, serial: 1)
    let b = ResourceID(device: 1, serial: 2)
    let c = ResourceID(device: 2, serial: 2)
    func writes(_ ids: [ResourceID]) -> CommandList {
        CommandList(ids.map { .writeBytes(buffer: $0, offset: 0, bytes: [1, 2, 3, 4]) })
    }
    #expect(!window.canMapUploads(CommandList([])))
    #expect(!window.canMapUploads(CommandList([.copy(source: a, destination: b)])))
    #expect(window.canMapUploads(writes([a, b, b])))
    window.submitted(fence: 10, resources: [b])
    window.submitted(fence: 11, resources: [a, b])
    #expect(window.canMapUploads(writes([c])))
    #expect(!window.canMapUploads(writes([c, c, b])))
    window.retired(fence: 11)
    #expect(window.canMapUploads(writes([a])))
    #expect(!window.canMapUploads(writes([a, b])))
    window.retired(fence: 10)
    #expect(window.canMapUploads(writes([a, b])))
}

@Test func submissionWindowBoundsWorkAndReusesRetiredFences() {
    var window = VulkanSubmissionWindow()
    for fence in 1...VulkanSubmissionWindow.limit {
        #expect(!window.isFull)
        window.submitted(fence: UInt64(fence), resources: [])
    }
    #expect(window.isFull)
    window.retired(fence: 2)
    #expect(!window.isFull)
    window.submitted(fence: 2, resources: [])
    #expect(window.isFull)
}

@Test func submissionWindowPinsPresentationIndependentlyOfCommandCapacity() {
    var window = VulkanSubmissionWindow()
    let source = ResourceID(device: 1, serial: 42)
    let write = CommandList([.writeBytes(buffer: source, offset: 0, bytes: [1, 2, 3, 4])])
    window.submitted(fence: 20, resources: [source], presentation: true)
    #expect(window.presenting == 20)
    #expect(!window.canMapUploads(write))
    for fence in 1...VulkanSubmissionWindow.limit {
        #expect(!window.isFull)
        window.submitted(fence: UInt64(fence), resources: [])
    }
    #expect(window.isFull)
    window.retired(fence: 20)
    #expect(window.presenting == nil)
    #expect(window.isFull)
    #expect(window.canMapUploads(write))
    window.submitted(fence: 20, resources: [source], presentation: true)
    window.retired(fence: 1)
    #expect(!window.isFull)
    #expect(!window.canMapUploads(write))
    window.retired(fence: 20)
    #expect(window.canMapUploads(write))
}
