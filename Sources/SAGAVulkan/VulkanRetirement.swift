import SAGATypes

extension VulkanDevice {
    /// A failed wait ends the caller's deadline. It does not end native ownership.
    struct QuarantinedSubmission {
        let batch: PendingBatch
        let pipelined: Bool
        let recording: PendingDispatchRecording?
    }

    func finishSubmission(fence: UInt64) {
        submissions.retired(fence: fence)
        wakeSubmissionWaiters()
    }

    func stopSubmissions() {
        terminal = true
        wakeSubmissionWaiters()
    }

    private func wakeSubmissionWaiters() {
        // A resumed job can turn out to be empty, fail validation, or use mapped writes.
        // Let every waiter recheck capacity so none depends on that job submitting a fence.
        let waiters = submissionWaiters
        submissionWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    /// Recording and allocation errors leave no pending commands. A lost device reported by
    /// vkQueueSubmit itself is different: keep the actual fence and all its dependencies.
    func failedSubmission(_ batch: PendingBatch, error: any Error, recording: Bool = false) {
        if batch.lostDuringQueueSubmit {
            quarantineSubmission(batch, pipelined: false, recording: recording)
            return
        }
        if case GPUError.deviceLost = error { stopSubmissions() }
        if recording { pendingDispatchRecording = nil }
        releaseBatch(batch)
    }

    func quarantineSubmission(_ batch: PendingBatch, pipelined: Bool, recording: Bool) {
        stopSubmissions()
        discardIdleDispatchRecording()
        let startMonitor = quarantine.isEmpty
        quarantine[batch.fence] = QuarantinedSubmission(
            batch: batch, pipelined: pipelined, recording: recording ? pendingDispatchRecording : nil
        )
        if recording { pendingDispatchRecording = nil }
        if startMonitor {
            // Deliberately retain this actor and its driver until real retirement, independently
            // of ticket cancellation and close(). No thread blocks on a stalled or broken driver.
            Task.detached { [self] in await monitorFailedSubmissions() }
        }
    }

    private func monitorFailedSubmissions() async {
        #if DEBUG
        await beforeFencePollForTesting?()
        #endif
        while !quarantine.isEmpty {
            for fence in Array(quarantine.keys) {
                let result = native.f.getFenceStatus(native.device, fence)
                // Vulkan's lost-device rules treat DEVICE_LOST as completed for native ownership.
                // Out-of-memory, NOT_READY and all other failures provide no such guarantee.
                guard result == VK.success || result == VK.deviceLost,
                      let pending = quarantine.removeValue(forKey: fence) else { continue }
                if pending.pipelined { finishSubmission(fence: fence) }
                releaseBatch(pending.batch)
                if let recording = pending.recording {
                    recording.retiredBuffers.forEach { native.destroy($0) }
                    recording.retiredPipelines.forEach { destroyHelper($0) }
                }
                #if DEBUG
                quarantinedReleasesForTesting += 1
                #endif
            }
            if !quarantine.isEmpty { try? await Task.sleep(for: .milliseconds(10)) }
        }
        // Failure is terminal. Core may already have retired any IDs and closed the owner.
        // Shared resources must outlive the last quarantined batch, even in a different list.
        let releases = deferredDestruction
        deferredDestruction.removeAll()
        for release in releases { release(self) }
    }
}
