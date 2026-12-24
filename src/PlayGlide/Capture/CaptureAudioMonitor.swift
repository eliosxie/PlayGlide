import AVFoundation
import AudioToolbox
import CoreAudio
import CoreMedia
import Foundation
import Synchronization

final class CaptureAudioDelegate: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, Sendable {
    let monitor: CaptureAudioMonitor

    init(monitor: CaptureAudioMonitor) { self.monitor = monitor }

    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        monitor.receive(sampleBuffer)
    }
}

/// The lock owns all mutable audio state. Only app-owned, read-only PCM enters the queue.
/// A bounded timer feeds up to 80 ms ahead plus one packet; backpressure cannot grow a task queue.
final class CaptureAudioMonitor: Sendable {
    /// Emit opt-in audio synchronization diagnostics to stderr (`PLAYGLIDE_AUDIO_TRACE=1`).
    static let traceEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_AUDIO_TRACE"] == "1"

    private struct TraceWindow {
        var lastSummaryHost: Double = 0
        var minGapUs: Double = .infinity
        var maxGapUs: Double = -.infinity
        var minHeadroomMs: Double = .infinity
        var maxHeadroomMs: Double = -.infinity
        var minEnqueuedHeadroomMs: Double = .infinity
        var minErrorMs: Double = .infinity
        var maxErrorMs: Double = -.infinity
        var lastPacketDurationMs: Double = 0
        var lateSkips = 0
        var rateCalls = 0
        var automaticFlushes = 0
        var discontinuityResets = 0
        var pauses = 0
        var aligns = 0
        var receivedInWindow = 0
        var enqueuedInWindow = 0

        mutating func resetWindow(at now: Double) {
            lastSummaryHost = now
            minGapUs = .infinity
            maxGapUs = -.infinity
            minHeadroomMs = .infinity
            maxHeadroomMs = -.infinity
            minEnqueuedHeadroomMs = .infinity
            minErrorMs = .infinity
            maxErrorMs = -.infinity
            lateSkips = 0
            rateCalls = 0
            automaticFlushes = 0
            discontinuityResets = 0
            pauses = 0
            aligns = 0
            receivedInWindow = 0
            enqueuedInWindow = 0
        }
    }

    private static func emitTrace(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    private struct PCM: Sendable {
        let data: CMReadOnlyDataBlockBuffer
        let format: CMFormatDescription
        let sampleCount: Int

        func enqueue(to output: any CaptureAudioPlayback, at pts: CMTime) -> Bool {
            data.withUnsafeBlockBuffer { data in
                var buffer: CMSampleBuffer?
                guard
                    CMAudioSampleBufferCreateReadyWithPacketDescriptions(
                        allocator: nil, dataBuffer: data, formatDescription: format, sampleCount: sampleCount,
                        presentationTimeStamp: pts, packetDescriptions: nil, sampleBufferOut: &buffer
                    ) == noErr, let buffer
                else { return false }
                output.enqueue(buffer)
                return true
            }
        }
    }

    private struct PublishedAudioTelemetry: Equatable {
        let status: AppText
        let rate: Float
        let muted: Bool
        let volume: Float
        let offsetMilliseconds: Double
    }

    /// Gently decays cold-start `autoSafetyOffsetSeconds` once steady-state buffered headroom stays well above
    /// `requiredHeadroom` for >= 2 s, and splits `audioMidstreamResyncs` from initial link alignment
    /// (`PLAYGLIDE_AUDIO_SAFETY_DECAY=0` restores permanently latched startup safety offset).
    static let audioSafetyDecayEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_AUDIO_SAFETY_DECAY"] != "0"
    /// Fixes initial-alignment `startLead` double-counting against `requiredHeadroom` and uses
    /// `AudioSyncController.steadyStartLead` (10 ms) (`PLAYGLIDE_AUDIO_STEADY_HEADROOM=0` restores legacy parity).
    static let audioSteadyHeadroomEnabled = AudioSyncController.steadyHeadroomEnabled
    private struct State {
        var active = false
        var playback: (any CaptureAudioPlayback)?
        var timer: (any DispatchSourceTimer)?
        var buffers = AudioBufferQueue<PCM>()
        var controller = AudioSyncController()
        var alignmentWaitStartedAt: Double?
        var coldAnchorWaitStartedAt: Double?
        var nextSequence: Int64 = 0
        var lastReceived: Double = 0
        var lastEnqueuedEnd: CMTime = .invalid
        var autoSafetyOffsetSeconds: Double = 0
        var safetyDecayEligibleSince: Double?
        var lastSafetyDecayAt: Double?
        var sampleRate: Double = 0
        var channels: UInt32 = 0
        var appliedGain: (volume: Float, muted: Bool)?
        var appliedOutputRequested: String?
        var appliedOutputUID: String?
        var appliedOutputIdentity: AudioOutputDeviceIdentity?
        var failedOutputDevices: [String: Double] = [:]
        var defaultOutputFailureCount = 0
        var defaultOutputRetryAfter: Double = 0
        var lastOutputRouteCheck: Double = 0
        var hasPumpQueue = false
        var routeCheckInFlight = false
        var lastTelemetry: PublishedAudioTelemetry?
        var lastTelemetryError: Double?
        var lastTelemetryTime: Double = 0
        var trace = TraceWindow()
    }
    private static let failedDeviceCooldownSeconds = 30.0
    static let defaultOutputRetryBackoffSeconds: [Double] = [0.25, 0.5, 1.0, 2.0]
    private let state = Mutex(State())
    private let routeCheckQueue = DispatchQueue(label: "com.eliosxie.PlayGlide.audio.routeCheck", qos: .userInitiated)
    private let mailbox: FrameMailbox
    private let generation: UUID
    private let failure: @Sendable (AppText) -> Void
    private let makePlayback: @Sendable () -> any CaptureAudioPlayback
    private let resolveOutputRoute: @Sendable (String) -> AudioOutputRouteResolution
    private let hostTime: @Sendable () -> Double
    private let immediatePump: Bool
    private let smoothSync: Bool
    private let trace: Bool
    private let installSystemObserver: Bool
    private let recoverDefaultOutputContinuously: Bool
    private let audioSafetyDecay: Bool
    private let audioSteadyHeadroom: Bool
    private let routeObserver = Mutex<CoreAudioOutputObserver?>(nil)

    init(
        mailbox: FrameMailbox, generation: UUID,
        makePlayback: @escaping @Sendable () -> any CaptureAudioPlayback = { SampleBufferAudioPlayback() },
        resolveOutputDevice: (@Sendable (String) -> String?)? = nil,
        resolveOutputRoute: (@Sendable (String) -> AudioOutputRouteResolution)? = nil,
        hostTime: @escaping @Sendable () -> Double = { mediaHostTime() },
        immediatePump: Bool = true,
        smoothSync: Bool = true,
        trace: Bool = CaptureAudioMonitor.traceEnabled,
        installSystemObserver: Bool = false,
        recoverDefaultOutputContinuously: Bool? = nil,
        audioSafetyDecay: Bool = CaptureAudioMonitor.audioSafetyDecayEnabled,
        audioSteadyHeadroom: Bool = CaptureAudioMonitor.audioSteadyHeadroomEnabled,
        failure: @escaping @Sendable (AppText) -> Void
    ) {
        self.mailbox = mailbox
        self.generation = generation
        self.failure = failure
        self.makePlayback = makePlayback
        if let resolveOutputRoute {
            self.resolveOutputRoute = resolveOutputRoute
        } else if let resolveOutputDevice {
            self.resolveOutputRoute = { requested in
                AudioOutputRouteResolution(targetUID: resolveOutputDevice(requested), physical: nil)
            }
        } else if installSystemObserver {
            self.resolveOutputRoute = { requested in
                let target = AudioOutputRouteResolver.resolvedDeviceUID(
                    requested: requested, available: CaptureCatalog.availableAudioOutputDevices())
                let physical = CaptureCatalog.resolveAudioOutputIdentity(uniqueID: target)
                return AudioOutputRouteResolution(targetUID: target, physical: physical)
            }
        } else {
            self.resolveOutputRoute = { requested in
                let target = AudioOutputRouteResolver.resolvedDeviceUID(
                    requested: requested, available: CaptureCatalog.availableAudioOutputDevices())
                return AudioOutputRouteResolution(targetUID: target, physical: nil)
            }
        }
        self.hostTime = hostTime
        self.immediatePump = immediatePump
        self.smoothSync = smoothSync
        self.trace = trace
        self.installSystemObserver = installSystemObserver
        self.audioSafetyDecay = audioSafetyDecay
        self.audioSteadyHeadroom = audioSteadyHeadroom
        self.recoverDefaultOutputContinuously = recoverDefaultOutputContinuously ?? installSystemObserver
    }

    func start(on queue: DispatchQueue? = nil) {
        let controls = mailbox.audioControls()
        let requestedOutput = controls.normalizedOutputDeviceID
        let resolution = resolveOutputRoute(requestedOutput)
        let startedAt = hostTime()
        let started: Bool = state.withLock {
            guard !$0.active else { return false }
            let output = makePlayback()
            let gain = (volume: controls.clampedVolume, muted: controls.muted)
            output.setOutputDevice(uniqueID: resolution.targetUID)
            if let latency = resolution.physical?.outputLatencySeconds {
                output.updateOutputLatency(latency)
            }
            output.setGain(volume: gain.volume, muted: gain.muted)
            $0.appliedGain = gain
            $0.appliedOutputRequested = requestedOutput
            $0.appliedOutputUID = resolution.targetUID
            $0.appliedOutputIdentity = resolution.physical
            $0.lastOutputRouteCheck = startedAt
            $0.playback = output
            $0.active = true
            $0.hasPumpQueue = queue != nil
            $0.routeCheckInFlight = false
            if let queue {
                let timer = DispatchSource.makeTimerSource(queue: queue)
                timer.schedule(deadline: .now(), repeating: .milliseconds(5), leeway: .milliseconds(1))
                timer.setEventHandler { [weak self] in self?.pump() }
                $0.timer = timer
                timer.resume()
            }
            return true
        }
        guard started else { return }
        if installSystemObserver {
            let observer = CoreAudioOutputObserver { [weak self] devicesChanged in
                self?.notifyAudioOutputChanged(devicesChanged: devicesChanged)
            }
            observer.start(observingDeviceID: resolution.physical?.deviceID)
            routeObserver.withLock { $0 = observer }
        }
        mailbox.mutate(generation) {
            $0.audioStatus = AppText("等待音频与视频呈现", "Waiting for audio and video")
            $0.audioMuted = controls.muted
            $0.audioVolume = controls.clampedVolume
            $0.audioOffsetMilliseconds = controls.clampedOffsetMilliseconds
        }
    }

    /// Re-resolves the active audio output route and physical latency off-lock (e.g. when macOS changes the
    /// default output device, plugs/unplugs an audio device, or updates the I/O buffer size) and applies any
    /// real change atomically. Duplicate notifications with identical physical identity are idempotent no-ops.
    func notifyAudioOutputChanged(devicesChanged: Bool = true) {
        let controls = mailbox.audioControls()
        let requestedOutput = controls.normalizedOutputDeviceID
        let now = hostTime()
        let queryOutput: String? = state.withLock { state -> String? in
            guard state.active else { return nil }
            if devicesChanged {
                state.failedOutputDevices.removeAll(keepingCapacity: true)
            }
            let blacklisted =
                !requestedOutput.isEmpty
                && state.failedOutputDevices[requestedOutput].map { now - $0 < Self.failedDeviceCooldownSeconds }
                    == true
            return blacklisted ? "" : requestedOutput
        }
        guard let queryOutput else { return }
        let resolution = resolveOutputRoute(queryOutput)
        let (observedDeviceID, shouldWakeRetry): (AudioObjectID?, Bool) = state.withLock { state in
            guard state.active else { return (nil, false) }
            if let output = state.playback {
                applyResolvedOutput(
                    resolution, requestedOutput: requestedOutput, now: now, flushed: false,
                    output: output, state: &state)
                return (state.appliedOutputIdentity?.deviceID, false)
            }
            // System audio route changed while awaiting default-output recovery backoff: wake immediately.
            if recoverDefaultOutputContinuously, state.defaultOutputRetryAfter > 0 {
                state.defaultOutputRetryAfter = 0
                return (resolution.physical?.deviceID, true)
            }
            return (nil, false)
        }
        if let observer = routeObserver.withLock({ $0 }) {
            observer.observeDevice(observedDeviceID)
        }
        if shouldWakeRetry {
            pump()
        }
    }

    func receive(_ buffer: CMSampleBuffer) {
        let controls = immediatePump ? mailbox.audioControls() : nil
        let outcome: (fellBackToDefault: Bool, failed: FailPayload?) = state.withLock {
            guard $0.active else { return (false, nil) }
            guard CMSampleBufferDataIsReady(buffer),
                let format = CMSampleBufferGetFormatDescription(buffer),
                let audio = format.audioStreamBasicDescription
            else {
                // Transient empty/unready audio packets during HDMI handshake must not kill video.
                resetPlayback(&$0, clearBuffers: false)
                mailbox.mutate(generation) {
                    $0.audioDropped += 1
                    $0.audioStatus = AppText("等待音频重同步", "Waiting to resync audio")
                }
                return (false, nil)
            }
            guard audio.mFormatID == kAudioFormatLinearPCM,
                audio.mSampleRate.isFinite, audio.mSampleRate >= 8_000, audio.mSampleRate <= 192_000,
                audio.mChannelsPerFrame > 0, audio.mChannelsPerFrame <= 8
            else {
                let payload = failLocked(
                    AppText(
                        "采集卡音频必须为 8–192 kHz、最多 8 声道的 PCM", "Capture audio must be 8–192 kHz PCM with up to 8 channels."),
                    state: &$0)
                return (false, payload)
            }
            let changed =
                $0.sampleRate != 0
                && ($0.sampleRate != audio.mSampleRate || $0.channels != audio.mChannelsPerFrame)
            if changed { resetPlayback(&$0, clearBuffers: true) }
            $0.sampleRate = audio.mSampleRate
            $0.channels = audio.mChannelsPerFrame
            // PCM sample count is authoritative, including drivers which omit the buffer duration.
            let sampleCount = CMSampleBufferGetNumSamples(buffer)
            let pts = CMSampleBufferGetPresentationTimeStamp(buffer)
            let duration = CMTime(
                value: Int64(sampleCount), timescale: Int32(audio.mSampleRate.rounded()))
            guard pts.isNumeric, pts.seconds >= 0, sampleCount > 0, duration.seconds <= 0.1 else {
                resetPlayback(&$0, clearBuffers: false)
                mailbox.mutate(generation) {
                    $0.audioDropped += 1
                    $0.audioStatus = AppText("等待音频重同步", "Waiting to resync audio")
                }
                return (false, nil)
            }
            guard let data = Self.copyPCM(buffer) else {
                resetPlayback(&$0, clearBuffers: false)
                mailbox.mutate(generation) {
                    $0.audioDropped += 1
                    $0.audioStatus = AppText("等待音频重同步", "Waiting to resync audio")
                }
                return (false, nil)
            }
            let result = $0.buffers.append(
                time: pts, duration: duration, payload: PCM(data: data, format: format, sampleCount: sampleCount),
                negativeJitterTolerance: smoothSync ? 0.002 : 0.000_001,
                committedBeforeSequence: $0.nextSequence)
            if trace {
                let gapUs = $0.buffers.lastGapSeconds * 1_000_000
                $0.trace.minGapUs = min($0.trace.minGapUs, gapUs)
                $0.trace.maxGapUs = max($0.trace.maxGapUs, gapUs)
                $0.trace.lastPacketDurationMs = duration.seconds * 1000
                $0.trace.receivedInWindow += 1
                if result.reset {
                    $0.trace.discontinuityResets += 1
                    Self.emitTrace(
                        String(
                            format: "PLAYGLIDE_AUDIO_EVENT kind=discontinuity gapUs=%.1f pts=%.4f durMs=%.2f",
                            gapUs, pts.seconds, duration.seconds * 1000))
                }
            }
            if result.reset { resetPlayback(&$0, clearBuffers: false) }
            $0.lastReceived = hostTime()
            mailbox.mutate(generation) {
                $0.audioReceived += 1
                $0.audioDropped += result.dropped
                $0.audioHistoryEvicted += result.evictedHistory
                $0.audioFormat = AppText(
                    "\(Int(audio.mSampleRate)) Hz · \(audio.mChannelsPerFrame) 声道 PCM",
                    "\(Int(audio.mSampleRate)) Hz · \(audio.mChannelsPerFrame)-channel PCM")
            }
            if let controls {
                let pumpResult = pumpLocked(&$0, controls: controls)
                return (pumpResult.fellBackToDefault, pumpResult.failed)
            }
            return (false, nil)
        }
        if let failed = outcome.failed {
            finishFailureOffLock(failed)
        } else if outcome.fellBackToDefault {
            notifyAudioOutputChanged(devicesChanged: false)
        }
    }

    private static func copyPCM(_ buffer: CMSampleBuffer) -> CMReadOnlyDataBlockBuffer? {
        guard let source = CMSampleBufferGetDataBuffer(buffer) else { return nil }
        let length = CMBlockBufferGetDataLength(source)
        guard length > 0, length <= 1_048_576 else { return nil }
        var data = Data(count: length)
        let copied = data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            guard let destination = bytes.baseAddress else { return false }
            return CMBlockBufferCopyDataBytes(source, atOffset: 0, dataLength: length, destination: destination)
                == noErr
        }
        return copied ? CMReadOnlyDataBlockBuffer(data) : nil
    }

    func pump() {
        let controls = mailbox.audioControls()
        let requestedOutput = controls.normalizedOutputDeviceID
        let now = hostTime()
        let check: (neededSync: Bool, scheduleAsyncRetry: Bool, flushed: Bool) = state.withLock { state in
            guard state.active else { return (false, false, false) }
            guard let output = state.playback else {
                let dueRetry = recoverDefaultOutputContinuously && now >= state.defaultOutputRetryAfter
                return (dueRetry, false, false)
            }
            let flushed = output.consumeAutomaticFlush()
            if state.appliedOutputRequested != requestedOutput {
                state.failedOutputDevices.removeValue(forKey: requestedOutput)
                return (true, false, flushed)
            }
            let blacklisted =
                !requestedOutput.isEmpty
                && state.failedOutputDevices[requestedOutput].map { now - $0 < Self.failedDeviceCooldownSeconds }
                    == true
            let periodicRetry =
                !requestedOutput.isEmpty && !blacklisted && now - state.lastOutputRouteCheck >= 1.0
            if flushed {
                return (true, false, true)
            }
            if periodicRetry {
                if state.hasPumpQueue {
                    guard !state.routeCheckInFlight else { return (false, false, false) }
                    state.lastOutputRouteCheck = now
                    state.routeCheckInFlight = true
                    return (false, true, false)
                }
                return (true, false, false)
            }
            return (false, false, false)
        }
        if check.scheduleAsyncRetry {
            routeCheckQueue.async { [weak self] in
                guard let self else { return }
                self.notifyAudioOutputChanged(devicesChanged: false)
                self.state.withLock { $0.routeCheckInFlight = false }
            }
        }
        let resolved = check.neededSync ? resolveOutputRoute(requestedOutput) : nil
        let (observedDeviceID, needsAsyncFallbackIdentity, failed) = state.withLock {
            state -> (AudioObjectID?, Bool, FailPayload?) in
            guard state.active else { return (nil, false, nil) }
            let result = pumpLocked(
                &state, controls: controls, preResolvedRoute: resolved, preFlushed: check.flushed)
            return (state.appliedOutputIdentity?.deviceID, result.fellBackToDefault, result.failed)
        }
        if let failed {
            finishFailureOffLock(failed)
            return
        }
        if check.neededSync, let observer = routeObserver.withLock({ $0 }) {
            observer.observeDevice(observedDeviceID)
        }
        if needsAsyncFallbackIdentity {
            notifyAudioOutputChanged(devicesChanged: false)
        }
    }

    private func applyResolvedOutput(
        _ resolution: AudioOutputRouteResolution, requestedOutput: String, now: Double, flushed: Bool,
        output: any CaptureAudioPlayback, state: inout State
    ) {
        let uidChanged = resolution.targetUID != state.appliedOutputUID
        let physicalChanged = resolution.physical != nil && resolution.physical != state.appliedOutputIdentity
        state.appliedOutputRequested = requestedOutput
        state.lastOutputRouteCheck = now
        if uidChanged || physicalChanged {
            if uidChanged {
                output.setOutputDevice(uniqueID: resolution.targetUID)
            }
            if let latency = resolution.physical?.outputLatencySeconds {
                output.updateOutputLatency(latency)
            }
            state.appliedOutputUID = resolution.targetUID
            state.appliedOutputIdentity = resolution.physical
        }
        if flushed || ((uidChanged || physicalChanged) && state.controller.rate > 0) {
            if trace {
                if flushed { state.trace.automaticFlushes += 1 }
                Self.emitTrace(
                    String(
                        format: "PLAYGLIDE_AUDIO_EVENT kind=%@ now=%.3f outLatMs=%.2f",
                        flushed ? "automaticFlush" : "routeChanged", now, output.outputLatencySeconds * 1000))
            }
            resetPlayback(&state, clearBuffers: false)
        }
    }

    private struct FailPayload: @unchecked Sendable {
        let message: AppText
        let timer: (any DispatchSourceTimer)?
        let playback: (any CaptureAudioPlayback)?
    }

    private func pumpLocked(
        _ state: inout State, controls: AudioPlaybackControls,
        preResolvedRoute: AudioOutputRouteResolution? = nil, preFlushed: Bool = false
    ) -> (fellBackToDefault: Bool, failed: FailPayload?) {
        guard state.active else { return (false, nil) }
        let now = hostTime()
        let gain = (volume: controls.clampedVolume, muted: controls.muted)
        var fellBackToDefault = false
        var output: any CaptureAudioPlayback
        if let existing = state.playback {
            output = existing
        } else {
            guard recoverDefaultOutputContinuously, now >= state.defaultOutputRetryAfter else {
                return (false, nil)
            }
            let replacement = makePlayback()
            if replacement.failure != nil {
                state.defaultOutputFailureCount += 1
                let backoffIndex = min(
                    Self.defaultOutputRetryBackoffSeconds.count - 1,
                    max(0, state.defaultOutputFailureCount - 1))
                state.defaultOutputRetryAfter = now + Self.defaultOutputRetryBackoffSeconds[backoffIndex]
                publishRecoveryWaitingStatus(state: &state, controls: controls, now: now)
                return (false, nil)
            }
            replacement.setOutputDevice(uniqueID: preResolvedRoute?.targetUID)
            if let latency = preResolvedRoute?.physical?.outputLatencySeconds {
                replacement.updateOutputLatency(latency)
            }
            replacement.setGain(volume: gain.volume, muted: gain.muted)
            state.appliedGain = gain
            state.playback = replacement
            state.appliedOutputRequested = controls.normalizedOutputDeviceID
            state.appliedOutputUID = preResolvedRoute?.targetUID
            state.appliedOutputIdentity = preResolvedRoute?.physical
            state.lastOutputRouteCheck = now
            state.defaultOutputRetryAfter = 0
            output = replacement
            fellBackToDefault = preResolvedRoute == nil
        }
        if state.appliedGain?.volume != gain.volume || state.appliedGain?.muted != gain.muted {
            output.setGain(volume: gain.volume, muted: gain.muted)
            state.appliedGain = gain
        }
        let requestedOutput = controls.normalizedOutputDeviceID
        if let preResolvedRoute {
            applyResolvedOutput(
                preResolvedRoute, requestedOutput: requestedOutput, now: now, flushed: preFlushed,
                output: output, state: &state)
        } else if preFlushed {
            if trace {
                state.trace.automaticFlushes += 1
                Self.emitTrace(
                    String(
                        format: "PLAYGLIDE_AUDIO_EVENT kind=automaticFlush now=%.3f outLatMs=%.2f",
                        now, output.outputLatencySeconds * 1000))
            }
            resetPlayback(&state, clearBuffers: false)
        }
        if let error = output.failure {
            if let failedUID = state.appliedOutputUID {
                // Dedicated output device failed or unplugged: blacklist it during cooldown so 1 Hz checks
                // do not create an endless disconnect loop, and recreate playback on system default.
                state.failedOutputDevices[failedUID] = now
                resetPlayback(&state, clearBuffers: false)
                let fallback = makePlayback()
                fallback.setOutputDevice(uniqueID: nil)
                fallback.setGain(volume: gain.volume, muted: gain.muted)
                state.playback = fallback
                state.appliedOutputUID = nil
                state.appliedOutputIdentity = nil
                state.lastOutputRouteCheck = now
                output = fallback
                fellBackToDefault = true
            } else if recoverDefaultOutputContinuously {
                // Default output failed: attempt one immediate swap for single route handoffs, then apply
                // bounded exponential backoff (0.25..2.0 s) so sustained no-output states never kill video
                // or rebuild AVSampleBufferAudioRenderer on every PCM packet (AVSampleBufferAudioRenderer.h:31-35).
                let previousFailures = state.defaultOutputFailureCount
                state.defaultOutputFailureCount += 1
                resetPlayback(&state, clearBuffers: false)
                if previousFailures == 0 {
                    let replacement = makePlayback()
                    if replacement.failure == nil {
                        replacement.setOutputDevice(uniqueID: nil)
                        replacement.setGain(volume: gain.volume, muted: gain.muted)
                        state.playback = replacement
                        state.appliedOutputIdentity = nil
                        state.lastOutputRouteCheck = now
                        state.defaultOutputRetryAfter = 0
                        output = replacement
                        fellBackToDefault = true
                        mailbox.mutate(generation) {
                            $0.audioStatus = AppText("音频输出已切换，正在恢复…", "Audio output changed; recovering…")
                        }
                    } else {
                        state.playback = nil
                        state.appliedOutputIdentity = nil
                        state.defaultOutputRetryAfter = now + Self.defaultOutputRetryBackoffSeconds[0]
                        publishRecoveryWaitingStatus(state: &state, controls: controls, now: now)
                        return (false, nil)
                    }
                } else {
                    state.playback = nil
                    state.appliedOutputIdentity = nil
                    let backoffIndex = min(
                        Self.defaultOutputRetryBackoffSeconds.count - 1,
                        max(0, state.defaultOutputFailureCount - 2))
                    state.defaultOutputRetryAfter = now + Self.defaultOutputRetryBackoffSeconds[backoffIndex]
                    publishRecoveryWaitingStatus(state: &state, controls: controls, now: now)
                    return (false, nil)
                }
            } else {
                // Default system output transiently disconnected in non-continuous mode: recover once if
                // replacement starts healthy, otherwise surface fatal failure once.
                let replacement = makePlayback()
                if replacement.failure == nil {
                    resetPlayback(&state, clearBuffers: false)
                    replacement.setOutputDevice(uniqueID: nil)
                    replacement.setGain(volume: gain.volume, muted: gain.muted)
                    state.playback = replacement
                    state.appliedOutputIdentity = nil
                    state.lastOutputRouteCheck = now
                    output = replacement
                    fellBackToDefault = true
                    mailbox.mutate(generation) {
                        $0.audioStatus = AppText("音频输出已切换，正在恢复…", "Audio output changed; recovering…")
                    }
                } else {
                    let payload = failLocked(
                        AppText("音频播放失败：\(error.chinese)", "Audio playback failed: \(error.english)"),
                        state: &state)
                    return (false, payload)
                }
            }
        }
        let anchor =
            now - state.lastReceived <= 0.25
            ? mailbox.audioReference(generation, now: now, maxAnchorAge: smoothSync ? 1.0 : 0.25) : nil
        let userOffsetSeconds = controls.offsetSeconds
        let outputLatency = smoothSync ? output.outputLatencySeconds : 0
        let requiredHeadroom = outputLatency > 0 ? outputLatency + 0.018 : 0
        // Sample synchronizer playback time and host clock back-to-back after locks/route checks so
        // rate slews never pass a stale hostTime into AVSampleBufferRenderSynchronizer.
        let buffers = state.buffers
        let playback = output.currentTime
        let playbackNow = smoothSync ? hostTime() : now
        let activeStartLead =
            audioSteadyHeadroom ? AudioSyncController.steadyStartLead : AudioSyncController.startLead
        // On macOS, wait briefly (up to 450 ms) if the very first video frame has a cold pipeline-compile
        // latency spike so initial alignment locks directly onto steady-state latency without startup setRate churn.
        var waitingForColdVideoSettle = false
        if smoothSync, requiredHeadroom > 0, state.controller.revision == nil, let anchor,
            let newestEnd = buffers.entries.last?.end
        {
            let userOffsetTime = CMTime(seconds: userOffsetSeconds, preferredTimescale: 1_000_000_000)
            let referenceStart: CMTime
            let coldSettleThreshold: Double
            if audioSteadyHeadroom {
                // Measure steady-state headroom relative to playbackNow (without double-counting startLead).
                referenceStart = CMTimeSubtract(anchor.mediaTime(at: playbackNow), userOffsetTime)
                coldSettleThreshold = 0.115
            } else {
                referenceStart = CMTimeSubtract(
                    anchor.mediaTime(at: playbackNow + AudioSyncController.startLead), userOffsetTime)
                coldSettleThreshold = 0.095
            }
            let available = CMTimeSubtract(newestEnd, referenceStart).seconds
            if available.isFinite, available > coldSettleThreshold {
                let started = state.coldAnchorWaitStartedAt ?? playbackNow
                state.coldAnchorWaitStartedAt = started
                if playbackNow - started < 0.45 {
                    waitingForColdVideoSettle = true
                }
            }
            if !waitingForColdVideoSettle {
                state.coldAnchorWaitStartedAt = nil
                if available.isFinite, available < requiredHeadroom {
                    state.autoSafetyOffsetSeconds = min(0.060, max(0, requiredHeadroom - available))
                } else {
                    state.autoSafetyOffsetSeconds = 0
                }
            }
        } else if !smoothSync {
            state.coldAnchorWaitStartedAt = nil
            state.autoSafetyOffsetSeconds = 0
            state.safetyDecayEligibleSince = nil
            state.lastSafetyDecayAt = nil
        }
        let bufferedHeadroom =
            (playback.isNumeric ? buffers.entries.last.map { CMTimeSubtract($0.end, playback).seconds } : nil)
        if audioSafetyDecay, smoothSync, requiredHeadroom > 0,
            state.controller.revision != nil, state.autoSafetyOffsetSeconds > 0
        {
            if let headroom = bufferedHeadroom, headroom >= requiredHeadroom + 0.015 {
                let eligibleSince = state.safetyDecayEligibleSince ?? playbackNow
                state.safetyDecayEligibleSince = eligibleSince
                if playbackNow - eligibleSince >= 2.0 {
                    let prevAt = state.lastSafetyDecayAt ?? playbackNow
                    let dt = max(0, playbackNow - prevAt)
                    state.lastSafetyDecayAt = playbackNow
                    let margin = max(0, headroom - (requiredHeadroom + 0.012))
                    let step = min(state.autoSafetyOffsetSeconds, min(margin, dt * 0.005))
                    if step > 0 {
                        let next = state.autoSafetyOffsetSeconds - step
                        state.autoSafetyOffsetSeconds = next < 0.0005 ? 0 : next
                        if state.autoSafetyOffsetSeconds == 0 {
                            state.safetyDecayEligibleSince = nil
                            state.lastSafetyDecayAt = nil
                        }
                    }
                }
            } else {
                state.safetyDecayEligibleSince = nil
                state.lastSafetyDecayAt = nil
            }
        }
        let effectiveOffsetSeconds = userOffsetSeconds + state.autoSafetyOffsetSeconds
        let offsetTime = CMTime(seconds: effectiveOffsetSeconds, preferredTimescale: 1_000_000_000)
        let preventSpeedup =
            smoothSync && requiredHeadroom > 0
            && (bufferedHeadroom.map { $0 < requiredHeadroom + 0.008 } ?? false)
        // A proposed alignment becomes the active clock only after playback is scheduled.
        var controller = state.controller
        let hardwareSmoothSync = smoothSync && requiredHeadroom > 0
        let action = controller.update(
            anchor: anchor, playbackTime: playback, now: playbackNow, offsetSeconds: userOffsetSeconds,
            safetyOffsetSeconds: state.autoSafetyOffsetSeconds,
            preventSpeedup: preventSpeedup,
            slewEntryThreshold: hardwareSmoothSync ? 0.045 : 0.015,
            slewExitThreshold: hardwareSmoothSync ? 0.010 : 0.004,
            startLead: activeStartLead,
            canAlign: !waitingForColdVideoSettle
                && (anchor.map {
                    buffers.contains(
                        CMTimeSubtract($0.mediaTime(at: playbackNow + activeStartLead), offsetTime))
                } ?? false))
        var alignment: (CMTime, Double)?
        switch action {
        case .pause:
            if trace {
                state.trace.pauses += 1
                Self.emitTrace(
                    String(
                        format: "PLAYGLIDE_AUDIO_EVENT kind=pause now=%.3f rxAgeMs=%.1f anchorNil=%@",
                        playbackNow, (playbackNow - state.lastReceived) * 1000, anchor == nil ? "true" : "false"))
            }
            resetPlayback(&state, clearBuffers: false)
        case .align(let time, let hostTime):
            if trace {
                state.trace.aligns += 1
                let availMs =
                    buffers.entries.last.map { CMTimeSubtract($0.end, time).seconds * 1000 } ?? -999
                Self.emitTrace(
                    String(
                        format: "PLAYGLIDE_AUDIO_EVENT kind=align now=%.3f pts=%.4f availMs=%.2f"
                            + " autoSafeMs=%.2f outLatMs=%.2f",
                        playbackNow, time.seconds, availMs, state.autoSafetyOffsetSeconds * 1000,
                        outputLatency * 1000))
            }
            if state.controller.rate > 0 { resetPlayback(&state, clearBuffers: false) }
            state.nextSequence = state.buffers.entries.first?.sequence ?? 0
            alignment = (time, hostTime)
        case .rate(let rate):
            if trace {
                state.trace.rateCalls += 1
                Self.emitTrace(
                    String(
                        format: "PLAYGLIDE_AUDIO_EVENT kind=rate now=%.3f rate=%.4f errMs=%.2f"
                            + " filtMs=%.2f headroomMs=%.2f",
                        playbackNow, rate, (controller.errorSeconds ?? 0) * 1000,
                        (controller.filteredErrorSeconds ?? 0) * 1000, (bufferedHeadroom ?? -999) * 1000))
            }
            // Anchor rate slews to the freshly sampled (media, host) pair; passing invalid times stalls
            // AVSampleBufferRenderSynchronizer's timebase by ~21 ms per call on macOS (R8).
            if playback.isNumeric {
                output.setRate(
                    rate, time: playback,
                    hostTime: CMTime(seconds: playbackNow, preferredTimescale: 1_000_000_000))
            } else {
                output.setRate(rate, time: .invalid, hostTime: .invalid)
            }
        case .none: break
        }
        guard let anchor, controller.rate > 0 else {
            state.controller = controller
            if state.alignmentWaitStartedAt != nil { finishAlignmentWait(&state, at: playbackNow, failed: true) }
            let telemetry = PublishedAudioTelemetry(
                status: AppText("等待音频与视频呈现", "Waiting for audio and video"), rate: 0, muted: controls.muted,
                volume: controls.clampedVolume, offsetMilliseconds: controls.clampedOffsetMilliseconds)
            if state.lastTelemetry != telemetry || state.lastTelemetryError != nil
                || playbackNow - state.lastTelemetryTime >= 0.05
            {
                state.lastTelemetry = telemetry
                state.lastTelemetryError = nil
                state.lastTelemetryTime = playbackNow
                mailbox.mutate(generation) {
                    $0.audioStatus = telemetry.status
                    $0.audioRate = telemetry.rate
                    $0.audioSyncErrorMilliseconds = nil
                    $0.audioMuted = telemetry.muted
                    $0.audioVolume = telemetry.volume
                    $0.audioOffsetMilliseconds = telemetry.offsetMilliseconds
                }
            }
            return (fellBackToDefault, nil)
        }
        let start = alignment?.0 ?? playback
        // Keep the renderer fed relative to both the target video anchor and the active audio playback cursor:
        // when video latency temporarily spikes (+30..+70 ms) while audio stays smoothly at 1.0x, computing
        // horizon solely from `anchor` shrinks enqueued headroom to `80 ms - err` and starves FigAudioQueue
        // below hardware output latency. Each sample still plays strictly at its own PTS on the timebase.
        let anchorHorizon = CMTimeSubtract(anchor.mediaTime(at: max(playbackNow, hostTime()) + 0.08), offsetTime)
        let playbackHorizon = CMTimeAdd(playback, CMTime(seconds: 0.08, preferredTimescale: 1_000_000_000))
        let horizon =
            alignment == nil && playback.isNumeric ? CMTimeMaximum(anchorHorizon, playbackHorizon) : anchorHorizon
        var enqueuedCount = 0
        for entry in state.buffers.entries where entry.sequence >= state.nextSequence {
            if CMTimeCompare(entry.end, start) <= 0 {
                if alignment == nil, trace {
                    state.trace.lateSkips += 1
                    Self.emitTrace(
                        String(
                            format: "PLAYGLIDE_AUDIO_EVENT kind=lateSkip now=%.3f entryEnd=%.4f start=%.4f lateMs=%.2f",
                            playbackNow, entry.end.seconds, start.seconds,
                            CMTimeSubtract(start, entry.end).seconds * 1000))
                }
                state.nextSequence = entry.sequence + 1
                continue
            }
            guard CMTimeCompare(entry.time, horizon) <= 0, output.isReady else { break }
            guard entry.payload.enqueue(to: output, at: entry.time) else {
                let payload = failLocked(
                    AppText("无法构建采集卡音频播放缓冲", "Could not create the capture audio playback buffer."),
                    state: &state, aligning: alignment != nil)
                return (false, payload)
            }
            enqueuedCount += 1
            state.lastEnqueuedEnd = entry.end
            state.nextSequence = entry.sequence + 1
        }
        if trace {
            state.trace.enqueuedInWindow += enqueuedCount
            if let bufferedHeadroom {
                state.trace.minHeadroomMs = min(state.trace.minHeadroomMs, bufferedHeadroom * 1000)
                state.trace.maxHeadroomMs = max(state.trace.maxHeadroomMs, bufferedHeadroom * 1000)
            }
            if playback.isNumeric, state.lastEnqueuedEnd.isNumeric {
                let enqHeadroomMs = CMTimeSubtract(state.lastEnqueuedEnd, playback).seconds * 1000
                state.trace.minEnqueuedHeadroomMs = min(state.trace.minEnqueuedHeadroomMs, enqHeadroomMs)
            }
            if let err = controller.errorSeconds {
                state.trace.minErrorMs = min(state.trace.minErrorMs, err * 1000)
                state.trace.maxErrorMs = max(state.trace.maxErrorMs, err * 1000)
            }
            if state.trace.lastSummaryHost == 0 { state.trace.lastSummaryHost = playbackNow }
            if playbackNow - state.trace.lastSummaryHost >= 1.0 {
                let t = state.trace
                let f = { (v: Double) -> String in v.isFinite ? String(format: "%.2f", v) : "-" }
                Self.emitTrace(
                    "PLAYGLIDE_AUDIO_TRACE t=\(String(format: "%.2f", playbackNow))"
                        + " pktMs=\(f(t.lastPacketDurationMs))"
                        + " rx=\(t.receivedInWindow) enq=\(t.enqueuedInWindow)"
                        + " gapUs=[\(f(t.minGapUs)),\(f(t.maxGapUs))]"
                        + " headMs=[\(f(t.minHeadroomMs)),\(f(t.maxHeadroomMs))]"
                        + " enqHeadMinMs=\(f(t.minEnqueuedHeadroomMs))"
                        + " errMs=[\(f(t.minErrorMs)),\(f(t.maxErrorMs))]"
                        + " filtMs=\(f((controller.filteredErrorSeconds ?? .nan) * 1000))"
                        + " rate=\(String(format: "%.4f", controller.rate))"
                        + " autoSafeMs=\(String(format: "%.1f", state.autoSafetyOffsetSeconds * 1000))"
                        + " outLatMs=\(String(format: "%.1f", outputLatency * 1000))"
                        + " lateSkips=\(t.lateSkips) rateCalls=\(t.rateCalls) flushes=\(t.automaticFlushes)"
                        + " pauses=\(t.pauses) aligns=\(t.aligns)"
                )
                state.trace.resetWindow(at: playbackNow)
            }
        }
        if let (time, hostTime) = alignment {
            guard enqueuedCount > 0 else {
                let started = state.alignmentWaitStartedAt ?? now
                state.alignmentWaitStartedAt = started
                let telemetry = PublishedAudioTelemetry(
                    status: AppText("等待音频输出", "Waiting for audio output"), rate: 0, muted: controls.muted,
                    volume: controls.clampedVolume, offsetMilliseconds: controls.clampedOffsetMilliseconds)
                state.lastTelemetry = telemetry
                state.lastTelemetryError = nil
                state.lastTelemetryTime = now
                mailbox.mutate(generation) {
                    $0.audioStatus = telemetry.status
                    $0.audioRate = telemetry.rate
                    $0.audioSyncErrorMilliseconds = nil
                    $0.audioAlignmentWaitMilliseconds = (now - started) * 1000
                    $0.audioMuted = telemetry.muted
                    $0.audioVolume = telemetry.volume
                    $0.audioOffsetMilliseconds = telemetry.offsetMilliseconds
                }
                return (fellBackToDefault, nil)
            }
            if let error = output.failure {
                if recoverDefaultOutputContinuously, state.appliedOutputUID == nil {
                    state.defaultOutputFailureCount += 1
                    resetPlayback(&state, clearBuffers: false)
                    state.playback = nil
                    state.appliedOutputIdentity = nil
                    let backoffIndex = min(
                        Self.defaultOutputRetryBackoffSeconds.count - 1,
                        max(0, state.defaultOutputFailureCount - 1))
                    state.defaultOutputRetryAfter = now + Self.defaultOutputRetryBackoffSeconds[backoffIndex]
                    publishRecoveryWaitingStatus(state: &state, controls: controls, now: now)
                    return (false, nil)
                }
                let payload = failLocked(
                    AppText("音频播放失败：\(error.chinese)", "Audio playback failed: \(error.english)"),
                    state: &state, aligning: true)
                return (false, payload)
            }
            output.setRate(1, time: time, hostTime: CMTime(seconds: hostTime, preferredTimescale: 1_000_000_000))
            finishAlignmentWait(&state, at: now)
        }
        state.controller = controller
        if controller.rate > 0, output.failure == nil {
            state.defaultOutputFailureCount = 0
            state.defaultOutputRetryAfter = 0
        }
        let status =
            controls.muted
            ? AppText("按视频呈现同步播放（已静音）", "Synced to video (muted)") : AppText("按视频呈现同步播放", "Synced to video")
        let telemetry = PublishedAudioTelemetry(
            status: status, rate: controller.rate, muted: controls.muted,
            volume: controls.clampedVolume, offsetMilliseconds: controls.clampedOffsetMilliseconds)
        let errorChanged: Bool
        switch (state.lastTelemetryError, controller.errorSeconds) {
        case (nil, nil): errorChanged = false
        case (let old?, let current?): errorChanged = abs(old - current) >= 0.0001
        default: errorChanged = true
        }
        if enqueuedCount > 0 || alignment != nil || state.lastTelemetry != telemetry
            || errorChanged || now - state.lastTelemetryTime >= 0.05
        {
            state.lastTelemetry = telemetry
            state.lastTelemetryError = controller.errorSeconds
            state.lastTelemetryTime = now
            mailbox.mutate(generation) {
                if enqueuedCount > 0 { $0.audioEnqueued += enqueuedCount }
                if alignment != nil {
                    if $0.audioResyncs > 0 { $0.audioMidstreamResyncs += 1 }
                    $0.audioResyncs += 1
                }
                $0.audioStatus = telemetry.status
                $0.audioRate = telemetry.rate
                $0.audioSyncErrorMilliseconds = controller.errorSeconds.map { $0 * 1000 }
                $0.audioMuted = telemetry.muted
                $0.audioVolume = telemetry.volume
                $0.audioOffsetMilliseconds = telemetry.offsetMilliseconds
            }
        }
        return (fellBackToDefault, nil)
    }

    private func publishRecoveryWaitingStatus(
        state: inout State, controls: AudioPlaybackControls, now: Double
    ) {
        let status = AppText("等待系统音频输出恢复…", "Waiting for audio output to recover…")
        let telemetry = PublishedAudioTelemetry(
            status: status, rate: 0, muted: controls.muted,
            volume: controls.clampedVolume, offsetMilliseconds: controls.clampedOffsetMilliseconds)
        if state.lastTelemetry != telemetry || state.lastTelemetryError != nil {
            state.lastTelemetry = telemetry
            state.lastTelemetryError = nil
            state.lastTelemetryTime = now
            mailbox.mutate(generation) {
                $0.audioStatus = status
                $0.audioRate = 0
                $0.audioSyncErrorMilliseconds = nil
                $0.audioMuted = telemetry.muted
                $0.audioVolume = telemetry.volume
                $0.audioOffsetMilliseconds = telemetry.offsetMilliseconds
            }
        }
    }

    private func finishAlignmentWait(_ value: inout State, at now: Double, failed: Bool = false) {
        let started = value.alignmentWaitStartedAt
        value.alignmentWaitStartedAt = nil
        guard started != nil || failed else { return }
        mailbox.mutate(generation) {
            if let started { $0.audioAlignmentWaitMilliseconds = (now - started) * 1000 }
            if failed { $0.audioAlignmentFailures += 1 }
        }
    }

    private func resetPlayback(_ value: inout State, clearBuffers: Bool) {
        if value.alignmentWaitStartedAt != nil { finishAlignmentWait(&value, at: hostTime()) }
        value.playback?.setRate(0, time: .invalid, hostTime: .invalid)
        value.playback?.flush()
        value.controller = AudioSyncController()
        value.coldAnchorWaitStartedAt = nil
        value.lastEnqueuedEnd = .invalid
        value.autoSafetyOffsetSeconds = 0
        value.safetyDecayEligibleSince = nil
        value.lastSafetyDecayAt = nil
        if clearBuffers { value.buffers.removeAll() }
        value.nextSequence = value.buffers.entries.first?.sequence ?? 0
    }

    private func failLocked(_ message: AppText, state value: inout State, aligning: Bool = false) -> FailPayload {
        if aligning || value.alignmentWaitStartedAt != nil {
            finishAlignmentWait(&value, at: hostTime(), failed: true)
        }
        resetPlayback(&value, clearBuffers: true)
        value.active = false
        value.hasPumpQueue = false
        value.routeCheckInFlight = false
        let timer = value.timer
        value.timer = nil
        let playback = value.playback
        value.playback = nil
        mailbox.mutate(generation) {
            $0.audioStatus = message
            $0.audioRate = 0
            $0.audioSyncErrorMilliseconds = nil
        }
        return FailPayload(message: message, timer: timer, playback: playback)
    }

    private func finishFailureOffLock(_ payload: FailPayload) {
        let observer = routeObserver.withLock { current -> CoreAudioOutputObserver? in
            let existing = current
            current = nil
            return existing
        }
        observer?.stop()
        payload.timer?.cancel()
        if let playback = payload.playback {
            playback.setRate(0, time: .invalid, hostTime: .invalid)
            playback.flush()
        }
        failure(payload.message)
    }

    func stop() {
        let observer = routeObserver.withLock { current -> CoreAudioOutputObserver? in
            let existing = current
            current = nil
            return existing
        }
        observer?.stop()
        let (timer, playback, alignmentStartedAt) = state.withLock {
            state -> ((any DispatchSourceTimer)?, (any CaptureAudioPlayback)?, Double?) in
            state.active = false
            state.hasPumpQueue = false
            state.routeCheckInFlight = false
            state.defaultOutputFailureCount = 0
            state.defaultOutputRetryAfter = 0
            let existingTimer = state.timer
            state.timer = nil
            let existingPlayback = state.playback
            state.playback = nil
            let startedAt = state.alignmentWaitStartedAt
            state.alignmentWaitStartedAt = nil
            state.controller = AudioSyncController()
            state.coldAnchorWaitStartedAt = nil
            state.lastEnqueuedEnd = .invalid
            state.autoSafetyOffsetSeconds = 0
            state.safetyDecayEligibleSince = nil
            state.lastSafetyDecayAt = nil
            state.buffers.removeAll()
            state.nextSequence = 0
            return (existingTimer, existingPlayback, startedAt)
        }
        // Teardown timer and CoreAudio/AVSampleBufferRenderSynchronizer off-lock to prevent priority inversion.
        timer?.cancel()
        if let playback {
            playback.setRate(0, time: .invalid, hostTime: .invalid)
            playback.flush()
        }
        let stopNow = alignmentStartedAt != nil ? hostTime() : 0
        mailbox.mutate(generation) {
            if let alignmentStartedAt {
                $0.audioAlignmentWaitMilliseconds = (stopNow - alignmentStartedAt) * 1000
            }
            $0.audioStatus = AppText("已停止", "Stopped")
            $0.audioRate = 0
        }
    }
}

/// Event-driven CoreAudio output route and device-parameter observer. All HAL queries run on its dedicated
/// background queue so real-time audio locks never block on `coreaudiod` IPC.
final class CoreAudioOutputObserver: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.playglide.audio.route", qos: .userInitiated)
    private let queueKey = DispatchSpecificKey<Bool>()
    private let onChange: @Sendable (Bool) -> Void
    private var active = false
    private var observedDeviceID: AudioObjectID?
    private var observedStreamID: AudioStreamID?
    private var defaultOutputListener: AudioObjectPropertyListenerBlock?
    private var devicesListener: AudioObjectPropertyListenerBlock?
    private var deviceParamListener: AudioObjectPropertyListenerBlock?
    private var streamLatencyListener: AudioObjectPropertyListenerBlock?

    init(onChange: @escaping @Sendable (Bool) -> Void) {
        self.onChange = onChange
        queue.setSpecific(key: queueKey, value: true)
    }

    deinit {
        stop()
    }

    func start(observingDeviceID deviceID: AudioObjectID?) {
        queue.async { [weak self] in
            guard let self, !self.active else { return }
            self.active = true
            let handler = self.onChange
            let defaultBlock: AudioObjectPropertyListenerBlock = { _, _ in
                NotificationCenter.default.post(name: .playGlideAudioOutputDevicesDidChange, object: nil)
                handler(false)
            }
            let devicesBlock: AudioObjectPropertyListenerBlock = { _, _ in
                NotificationCenter.default.post(name: .playGlideAudioOutputDevicesDidChange, object: nil)
                handler(true)
            }
            self.defaultOutputListener = defaultBlock
            self.devicesListener = devicesBlock
            var defaultAddress = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            var devicesAddress = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDevices,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            AudioObjectAddPropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &defaultAddress, self.queue, defaultBlock)
            AudioObjectAddPropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &devicesAddress, self.queue, devicesBlock)
            self.attachDeviceListenersLocked(deviceID)
        }
    }

    func observeDevice(_ deviceID: AudioObjectID?) {
        queue.async { [weak self] in
            guard let self, self.active else { return }
            self.attachDeviceListenersLocked(deviceID)
        }
    }

    func stop() {
        if DispatchQueue.getSpecific(key: queueKey) == true {
            stopLocked()
        } else {
            queue.sync {
                stopLocked()
            }
        }
    }

    private func stopLocked() {
        guard active else { return }
        active = false
        detachDeviceListenersLocked()
        if let defaultOutputListener {
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &address, queue, defaultOutputListener)
            self.defaultOutputListener = nil
        }
        if let devicesListener {
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDevices,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &address, queue, devicesListener)
            self.devicesListener = nil
        }
    }

    /// Property addresses attached to the active CoreAudio output device so hardware/Bluetooth
    /// profile switches (e.g. A2DP <-> HFP) trigger immediate latency re-query (AudioHardwareBase.h:750, 753).
    static let observedDevicePropertyAddresses: [AudioObjectPropertyAddress] = [
        AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyBufferFrameSize,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain),
        AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain),
        AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyLatency,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain),
        AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertySafetyOffset,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain),
    ]

    private func attachDeviceListenersLocked(_ deviceID: AudioObjectID?) {
        guard observedDeviceID != deviceID else { return }
        detachDeviceListenersLocked()
        guard let deviceID, deviceID != AudioObjectID(kAudioObjectUnknown) else { return }
        let handler = onChange
        let block: AudioObjectPropertyListenerBlock = { _, _ in
            handler(false)
        }
        deviceParamListener = block
        observedDeviceID = deviceID
        for var address in Self.observedDevicePropertyAddresses {
            AudioObjectAddPropertyListenerBlock(deviceID, &address, queue, block)
        }
        // Also observe first output stream latency (AudioHardwareBase.h:1094, 1124).
        var streamsAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain)
        var streamsSize: UInt32 = 0
        if AudioObjectGetPropertyDataSize(deviceID, &streamsAddress, 0, nil, &streamsSize) == noErr,
            streamsSize >= UInt32(MemoryLayout<AudioStreamID>.size)
        {
            var streams = [AudioStreamID](repeating: 0, count: Int(streamsSize) / MemoryLayout<AudioStreamID>.size)
            if AudioObjectGetPropertyData(deviceID, &streamsAddress, 0, nil, &streamsSize, &streams) == noErr,
                let firstStream = streams.first, firstStream != AudioObjectID(kAudioObjectUnknown)
            {
                let streamBlock: AudioObjectPropertyListenerBlock = { _, _ in
                    handler(false)
                }
                observedStreamID = firstStream
                streamLatencyListener = streamBlock
                var streamLatencyAddress = AudioObjectPropertyAddress(
                    mSelector: kAudioStreamPropertyLatency,
                    mScope: kAudioObjectPropertyScopeGlobal,
                    mElement: kAudioObjectPropertyElementMain)
                AudioObjectAddPropertyListenerBlock(firstStream, &streamLatencyAddress, queue, streamBlock)
            }
        }
    }

    private func detachDeviceListenersLocked() {
        if let streamID = observedStreamID, let streamBlock = streamLatencyListener {
            var streamLatencyAddress = AudioObjectPropertyAddress(
                mSelector: kAudioStreamPropertyLatency,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(streamID, &streamLatencyAddress, queue, streamBlock)
        }
        observedStreamID = nil
        streamLatencyListener = nil
        guard let deviceID = observedDeviceID, let block = deviceParamListener else {
            observedDeviceID = nil
            deviceParamListener = nil
            return
        }
        for var address in Self.observedDevicePropertyAddresses {
            AudioObjectRemovePropertyListenerBlock(deviceID, &address, queue, block)
        }
        observedDeviceID = nil
        deviceParamListener = nil
    }
}

/// Kept behind an injectable boundary so synchronization tests never open an audio output device.
protocol CaptureAudioPlayback: AnyObject {
    var currentTime: CMTime { get }
    var isReady: Bool { get }
    var failure: AppText? { get }
    var outputLatencySeconds: Double { get }
    func setRate(_ rate: Float, time: CMTime, hostTime: CMTime)
    func setGain(volume: Float, muted: Bool)
    func setOutputDevice(uniqueID: String?)
    func updateOutputLatency(_ seconds: Double)
    func consumeAutomaticFlush() -> Bool
    func enqueue(_ buffer: CMSampleBuffer)
    func flush()
}

extension CaptureAudioPlayback {
    var outputLatencySeconds: Double { 0 }
    func updateOutputLatency(_ seconds: Double) {}
}

final class SampleBufferAudioPlayback: CaptureAudioPlayback {
    private final class FlushFlag: Sendable {
        let value = Mutex(false)
    }
    private let renderer = AVSampleBufferAudioRenderer()
    private let synchronizer = AVSampleBufferRenderSynchronizer()
    private let flushedAutomatically = FlushFlag()
    private var flushObserver: (any NSObjectProtocol)?
    private(set) var outputLatencySeconds: Double

    init() {
        outputLatencySeconds = 0
        synchronizer.addRenderer(renderer)
        synchronizer.delaysRateChangeUntilHasSufficientMediaData = false
        renderer.audioTimePitchAlgorithm = .varispeed
        let flag = flushedAutomatically
        flushObserver = NotificationCenter.default.addObserver(
            forName: .AVSampleBufferAudioRendererWasFlushedAutomatically, object: renderer, queue: nil
        ) { _ in
            flag.value.withLock { $0 = true }
        }
    }

    deinit {
        if let flushObserver { NotificationCenter.default.removeObserver(flushObserver) }
    }

    var currentTime: CMTime { synchronizer.currentTime() }
    var isReady: Bool { renderer.isReadyForMoreMediaData }
    var failure: AppText? {
        renderer.status == .failed
            ? renderer.error.map { AppText(error: $0) } ?? AppText("系统音频输出不可用", "System audio output is unavailable.")
            : nil
    }
    func setRate(_ rate: Float, time: CMTime, hostTime: CMTime) {
        synchronizer.setRate(rate, time: time, atHostTime: hostTime)
    }
    func setGain(volume: Float, muted: Bool) {
        let clamped = volume.isFinite ? min(1, max(0, volume)) : 1
        if renderer.volume != clamped { renderer.volume = clamped }
        if renderer.isMuted != muted { renderer.isMuted = muted }
    }
    func setOutputDevice(uniqueID: String?) {
        if renderer.audioOutputDeviceUniqueID != uniqueID {
            renderer.audioOutputDeviceUniqueID = uniqueID
        }
    }
    func updateOutputLatency(_ seconds: Double) {
        if seconds.isFinite {
            outputLatencySeconds = min(0.25, max(0, seconds))
        }
    }
    func consumeAutomaticFlush() -> Bool {
        flushedAutomatically.value.withLock {
            let value = $0
            $0 = false
            return value
        }
    }
    func enqueue(_ buffer: CMSampleBuffer) { renderer.enqueue(buffer) }
    func flush() { renderer.flush() }
}
