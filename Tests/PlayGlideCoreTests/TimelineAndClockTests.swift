import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit
import Synchronization
import Testing

@testable import PlayGlide

/// Pure timing logic: no capture device, GPU, or display is required.
struct TimelineAndClockTests {
    @Test func holdRespectsLiveSixtyToOneTwentySettingsOnlyWhenEnabled() {
        var settings = SessionDraft()
        settings.interpolation = .double
        for enabled in [false, true, false] {
            settings.allowSixtyToOneTwenty = enabled
            for override in [nil, false, true] as [Bool?] {
                let active = PipelineSession.sixtyToOneTwentyForHold(
                    settings: settings, followSettings: true, envOverride: override)
                let legacy = PipelineSession.sixtyToOneTwentyForHold(
                    settings: settings, followSettings: false, envOverride: override)
                #expect(legacy == (override == true))
                #expect(active == (override ?? enabled))
                for tick in [1.0 / 60, 1001.0 / 60_000] {
                    func passthrough(_ preset: InputPreset, _ quality: HybridQuality, transport: Double) -> Bool {
                        FrameProcessor.shouldPassthroughHighRefresh(
                            deltaSeconds: tick, schedulingSeconds: tick, transportSeconds: transport,
                            multiplier: 2, inputSize: preset.size, source: .captureCard,
                            contentMode: .automatic, hybridQuality: quality, sixtyToOneTwentyOnSixtyHz: active)
                    }
                    #expect(passthrough(.hd1080, .hd1080, transport: tick) == !active)
                    #expect(passthrough(.uhd4K, .fast720, transport: tick) == !active)
                    #expect(passthrough(.uhd4K, .hd1080, transport: tick))
                    #expect(!passthrough(.hd1080, .hd1080, transport: tick / 2))
                }
            }
        }
    }

    @Test func backwardAndInvalidTimestampsResetOrRejectHistory() {
        var cadence = ContentCadence()
        let tick = CMTime(value: 1, timescale: 30)
        _ = cadence.accept(time: tick, duration: tick, sequence: 0, duplicate: false)
        #expect(
            cadence.accept(time: .zero, duration: tick, sequence: 1, duplicate: false)
                == .keep(reset: true, interval: tick))
        #expect(cadence.accept(time: .invalid, duration: tick, sequence: 2, duplicate: false) == .invalid)
    }

    @Test func fractionalCadenceRetainsExactRationalTime() {
        let tick = CMTime(value: 1001, timescale: 60_000)
        let content = CMTimeMultiply(tick, multiplier: 2)
        let quarter = CMTimeMultiplyByRatio(content, multiplier: 1, divisor: 4)
        #expect(CMTimeCompare(CMTimeMultiply(quarter, multiplier: 4), content) == 0)
        #expect(abs(1 / content.seconds - 30000.0 / 1001) < 1e-8)
    }

    @Test func timelineSpacesFramesAndSelectsLatestDueFrame() {
        var queue = FrameTimeline()
        let a = UUID()
        let b = UUID()
        let c = UUID()
        #expect(queue.enqueue(id: a, pts: 0, now: 10, delay: 0).isEmpty)
        _ = queue.enqueue(id: b, pts: 1.0 / 60, now: 10, delay: 0)
        _ = queue.enqueue(id: c, pts: 2.0 / 60, now: 10, delay: 0)
        #expect(queue.take(now: 10).selected == a)
        #expect(queue.take(now: 10.01).selected == nil)
        let selection = queue.take(now: 10.04)
        #expect(selection.selected == c)
        #expect(selection.skipped == [b])
    }

    @Test func earlyDisplayCallbackDoesNotCauseAlternatingOriginalFrameDrops() {
        var queue = FrameTimeline()
        let a = UUID()
        let b = UUID()
        let c = UUID()
        _ = queue.enqueue(id: a, pts: 0, now: 0, delay: 1.0 / 60)
        _ = queue.enqueue(id: b, pts: 1.0 / 60, now: 0, delay: 1.0 / 60)
        #expect(queue.take(now: 1.0 / 60 - 0.0001).selected == nil)
        _ = queue.enqueue(id: c, pts: 2.0 / 60, now: 0.02, delay: 1.0 / 60)
        let first = queue.take(now: 2.0 / 60 + 0.0001)
        #expect(first.selected == a)
        #expect(first.skipped.isEmpty)
        #expect(queue.take(now: 3.0 / 60 + 0.0001).selected == b)
        #expect(queue.take(now: 4.0 / 60 + 0.0001).selected == c)
    }

    @Test func timelineBoundsQueueAndRebasesAfterLongStall() {
        var queue = FrameTimeline(capacity: 2)
        let a = UUID()
        let b = UUID()
        let c = UUID()
        _ = queue.enqueue(id: a, pts: 0, now: 0, delay: 0)
        _ = queue.enqueue(id: b, pts: 0.01, now: 0, delay: 0)
        #expect(queue.enqueue(id: c, pts: 0.02, now: 0, delay: 0) == [a])
        #expect(queue.items.count == 2)
        let fresh = UUID()
        #expect(queue.enqueue(id: fresh, pts: 0.03, now: 5, delay: 0) == [b, c])
        #expect(queue.take(now: 5).selected == fresh)
    }

    @Test func displayedRateUsesActualFiveSecondCounterDeltasAndFallsToZeroWhenStopped() {
        var window = FrameRateWindow()
        _ = window.record(time: 0, input: 0, content: 0, generated: 0, presented: 0)
        for tick in 1...30 {
            let count = tick * 30 - (tick % 2)
            let rates = window.record(
                time: Double(tick) / 2, input: count,
                content: tick * 15, generated: tick * 15, presented: count)
            if tick >= 10 { #expect(abs(rates.presented - 60) < 1e-8) }
        }
        for tick in 31...40 {
            let rates = window.record(
                time: Double(tick) / 2, input: 900,
                content: 450, generated: 450, presented: 900)
            if tick == 40 { #expect(rates.presented == 0) }
        }
    }

    @Test func futureScanoutLeadDoesNotDiscardValidQueuedFrames() {
        var clock = DisplayClock()
        var queue = FrameTimeline()
        let a = UUID()
        let b = UUID()
        _ = queue.enqueue(id: a, pts: 0, now: 10, delay: 1.0 / 60)
        _ = queue.enqueue(id: b, pts: 1.0 / 60, now: 10, delay: 1.0 / 60)
        let selectedTime = clock.sourceTime(target: 10.1, now: 10.02)
        #expect(abs(selectedTime - 10.02) < 1e-8)
        #expect(queue.take(now: selectedTime).selected == a)
        // A delayed CPU callback must not move the display-clock phase.
        let nextTime = clock.sourceTime(target: 10.1 + 1.0 / 60, now: 10.04)
        #expect(abs(nextTime - (10.02 + 1.0 / 60)) < 1e-8)
        #expect(queue.take(now: nextTime).selected == b)
    }

    @Test func displayClockTracksGrowingSystemLeadWithoutTreatingFramesAsLate() {
        var clock = DisplayClock()
        _ = clock.sourceTime(target: 10.02, now: 10)
        #expect(abs(clock.sourceTime(target: 10.08, now: 10.03) - 10.03) < 1e-8)
        #expect(abs(clock.sourceTime(target: 10.1, now: 10.057) - 10.05) < 1e-8)
    }

    @Test func displayClockDistinguishesAnAbsentCallbackFromASlowerRefreshRate() throws {
        var clock = DisplayClock()
        let refresh = 1.0 / 120
        let start = 10.0
        #expect(clock.observeRefresh(target: start) == nil)
        let intervals = try [1, 3, 4, 6, 8, 9].map { tick in
            let interval = clock.observeRefresh(target: start + Double(tick) * refresh)
            return try #require(interval)
        }
        for (measured, periods) in zip(intervals, [1.0, 1, 1, 1, 2, 1]) {
            #expect(abs(measured - periods * refresh) < 1e-9)
        }
        #expect(clock.observeRefresh(target: start + 1) == nil)
        let resumeInterval = clock.observeRefresh(target: start + 1 + refresh)
        let resumed = try #require(resumeInterval)
        #expect(abs(resumed - refresh) < 1e-9)
    }

    @Test func aShorterSystemLeadCannotKeepTheConsumerFarBehindTheHostClock() {
        var clock = DisplayClock()
        _ = clock.sourceTime(target: 10.08, now: 10)
        for tick in 1...120 {
            let now = 10 + Double(tick) / 60
            let selected = clock.sourceTime(target: now + 0.03, now: now)
            #expect(selected <= now + 1e-8)
            #expect(now - selected <= 1.0 / 120 + 1e-8)
            if tick > 10 { #expect(abs(selected - now) < 0.001) }
        }
    }

    @Test func unpaidTwoTickBurstSlipDecaysStepwiseWithoutClockSnapOrFiftyMsFreeze() {
        let tick = CMTime(value: 500, timescale: 30_000)
        var cadence = ContentCadence(
            preservingRepeatedTransport: true, toleratingContentHitches: true, adaptiveHarmonicRate: true,
            interactiveSixtyGuard: true, slipAwareThirtyReturn: true, symmetricBurstSlip: true,
            cadenceSlipGuard: true)
        var clock = CaptureClock(filtersOutlierJitter: true, guardSawtoothConsistent: true)
        var sequence: Int64 = 0
        var arrival = 100.0
        var previousPaced: CMTime?
        var previousAnchor: Double?
        var maxPacedStepTicks = 0.0
        var resets = 0
        var maxAnchorJump = 0.0
        var steppedExpirations = 0

        func feed(_ duplicate: Bool, _ dt: Double, record: Bool) {
            let pts = CMTimeMultiply(tick, multiplier: Int32(sequence))
            arrival += dt
            let decision = cadence.accept(
                time: pts, duration: tick, sequence: sequence, duplicate: duplicate, arrival: arrival)
            sequence += 1
            guard case .keep(let reset, let interval) = decision else { return }
            let paced = CMTimeSubtract(pts, cadence.phaseSlipOffset)
            let expired = cadence.expiredPhaseSlipOffset
            if !reset, CMTimeCompare(expired, .zero) != 0 {
                if record, abs(expired.seconds - tick.seconds) < 0.001 {
                    steppedExpirations += 1
                }
                clock.rebase(ptsShift: expired.seconds, pts: paced.seconds, arrival: arrival)
            }
            let anchor = clock.anchor(
                pts: paced.seconds, arrival: arrival,
                interval: (cadence.schedulingInterval ?? interval).seconds)
            if record {
                if reset { resets += 1 }
                if let previousPaced {
                    let step = CMTimeSubtract(paced, previousPaced)
                    maxPacedStepTicks = max(maxPacedStepTicks, step.seconds / tick.seconds)
                    if let previousAnchor {
                        let jump = abs((anchor - previousAnchor) - step.seconds)
                        maxAnchorJump = max(maxAnchorJump, jump)
                    }
                }
            }
            previousPaced = paced
            previousAnchor = anchor
        }

        // Warm up steady 30-over-60 sawtooth cadence (~40 pairs).
        feed(false, 0.0180, record: false)
        for _ in 0..<40 {
            feed(true, 0.0185, record: false)
            feed(false, 0.0148, record: false)
        }
        // Replay 3 consecutive 10-frame upstream-drop cycles: CDDDC + DCDCD (4 content frames / 166.7 ms).
        for _ in 0..<3 {
            feed(true, 0.0185, record: true)
            feed(true, 0.0004, record: true)
            feed(true, 0.0003, record: true)
            feed(false, 0.0360, record: true)
            feed(true, 0.0185, record: true)
            feed(false, 0.0185, record: true)
            feed(true, 0.0185, record: true)
            feed(false, 0.0185, record: true)
            feed(true, 0.0185, record: true)
            feed(false, 0.0185, record: true)
        }

        #expect(resets == 0)
        #expect(steppedExpirations == 6)
        #expect(maxPacedStepTicks <= 3.05)
        #expect(maxAnchorJump < 0.005)
        #expect(CMTimeCompare(cadence.phaseSlipOffset, .zero) == 0)
    }

    @Test func recoveredFourOneOneBurstPreservesZeroMissingSlots() {
        let tick = CMTime(value: 500, timescale: 30_000)
        var cadence = ContentCadence(
            preservingRepeatedTransport: true, toleratingContentHitches: true, adaptiveHarmonicRate: true,
            interactiveSixtyGuard: true, slipAwareThirtyReturn: true, symmetricBurstSlip: true,
            cadenceSlipGuard: true)
        var sequence: Int64 = 0
        var arrival = 100.0
        var previousPaced: CMTime?
        var maxPacedStepTicks = 0.0
        var totalExpired = 0.0

        func feed(_ duplicate: Bool, _ dt: Double, record: Bool) {
            let pts = CMTimeMultiply(tick, multiplier: Int32(sequence))
            arrival += dt
            let decision = cadence.accept(
                time: pts, duration: tick, sequence: sequence, duplicate: duplicate, arrival: arrival)
            sequence += 1
            guard case .keep(let reset, _) = decision else { return }
            let paced = CMTimeSubtract(pts, cadence.phaseSlipOffset)
            if record {
                #expect(!reset)
                totalExpired += abs(cadence.expiredPhaseSlipOffset.seconds)
                if let previousPaced {
                    let step = CMTimeSubtract(paced, previousPaced)
                    maxPacedStepTicks = max(maxPacedStepTicks, step.seconds / tick.seconds)
                }
            }
            previousPaced = paced
        }

        feed(false, 0.0180, record: false)
        for _ in 0..<12 {
            feed(true, 0.0180, record: false)
            feed(false, 0.0153, record: false)
        }
        // Genuine FIFO-buffered 4,1,1 burst: 2 immediate 1-tick make-up frames pay back +2t cleanly.
        feed(true, 0.0185, record: true)
        feed(true, 0.0004, record: true)
        feed(true, 0.0004, record: true)
        feed(false, 0.0360, record: true)
        feed(false, 0.0185, record: true)
        feed(false, 0.0185, record: true)
        feed(true, 0.0180, record: true)
        feed(false, 0.0180, record: true)

        #expect(maxPacedStepTicks <= 2.05)
        #expect(totalExpired < 1e-9)
        #expect(CMTimeCompare(cadence.phaseSlipOffset, .zero) == 0)
    }

    @Test func lateSelectionEventGuardSlackRespectsToggleAndRefreshBudget() {
        let budget = DrawableSelectionBudget()
        #expect(budget.unsignaledEventGuardSlack(refreshInterval: 1.0 / 120.0, enabled: false) == 0)
        #expect(
            abs(
                budget.unsignaledEventGuardSlack(refreshInterval: 1.0 / 120.0, enabled: true)
                    - DrawableSelectionBudget.defaultUnsignaledEventGuardSlack) < 1e-6)
        #expect(
            abs(
                budget.unsignaledEventGuardSlack(refreshInterval: 1.0 / 60.0, enabled: true)
                    - DrawableSelectionBudget.defaultUnsignaledEventGuardSlack) < 1e-6)
        // High refresh (240 Hz, 4.17 ms) caps slack at 66% of refresh interval so normal_sel is never blocked.
        let slack240 = budget.unsignaledEventGuardSlack(refreshInterval: 1.0 / 240.0, enabled: true)
        #expect(slack240 > 0.002 && slack240 <= (1.0 / 240.0) * 0.66 + 1e-9)
    }

    @Test func asyncPrecomputeHeadroomCoversLowJitterModesWithoutAddingFourKLatency() {
        let interval = 1001.0 / 30_000.0
        let outputInterval = interval / 2.0

        func runSteady(
            jitterAmp: Double, computeBurst: Double = 0, precomputeHeadroom: Double,
            triggerMissAtPair: Int? = nil
        ) -> Double {
            var controller = LivePresentationController(decoupledPlayoutBound: true, smoothDelayGrowth: false)
            var lastDelay = 0.0
            var missCount = 0
            var lastMissAt = 0.0
            for idx in 1...24 {
                let pts = Double(idx) * interval
                let jitter = (idx % 2 == 0 ? 1.0 : -1.0) * jitterAmp
                let arrival = 10.0 + pts + jitter
                let anchor = controller.anchor(pts: pts, arrival: arrival, interval: interval)
                if triggerMissAtPair == idx {
                    missCount += 1
                    lastMissAt = arrival
                }
                var pair = controller.beginPair(
                    sequence: Int64(idx), pts: pts, anchor: anchor, interval: interval,
                    multiplier: 2, bufferedFrames: 1, now: arrival, learnsCaptureBursts: true,
                    targetPresentationMissCount: missCount, lastTargetPresentationMissAt: lastMissAt,
                    precomputeGPUHeadroom: precomputeHeadroom)
                // Uncorrelated VT compute spike on odd index so arrivalHigh + computeHigh models real 4K UVC.
                let compute = 0.0175 + ((idx % 7 == 1) ? computeBurst : 0)
                let ready = arrival + compute
                _ = pair.frame(pts: pts - outputInterval, ready: ready, bufferedFrames: 1)
                _ = pair.frame(pts: pts, ready: ready, bufferedFrames: 1)
                controller.complete(
                    pair, requiredDelay: pair.requiredDelay, execution: compute, now: ready,
                    inputArrival: arrival)
                lastDelay = pair.delay
            }
            return lastDelay
        }

        // Low-jitter 1440p/1080p capture: OFF pins at reqP95 + 1 ms; ON covers 5 ms async GPU precompute.
        let lowJitterOff = runSteady(jitterAmp: 0.0002, precomputeHeadroom: 0)
        let lowJitterOn = runSteady(jitterAmp: 0.0002, precomputeHeadroom: 0.005)
        #expect(lowJitterOn - lowJitterOff >= 0.0035 && lowJitterOn - lowJitterOff <= 0.0045)

        // Low-jitter backoff after targetPresentationMiss: OFF is stuck (0 ms headroom); ON backs off toward +8.33 ms.
        let lowJitterMissOff = runSteady(jitterAmp: 0.0002, precomputeHeadroom: 0, triggerMissAtPair: 20)
        let lowJitterMissOn = runSteady(jitterAmp: 0.0002, precomputeHeadroom: 0.005, triggerMissAtPair: 20)
        #expect(abs(lowJitterMissOff - lowJitterOff) < 1e-6)
        #expect(lowJitterMissOn > lowJitterOn + 0.002)

        // High-jitter 4K capture (uncorrelated UVC jitter + VT variance): ON matches OFF within 0.000 ms.
        let highJitterOff = runSteady(jitterAmp: 0.005, computeBurst: 0.006, precomputeHeadroom: 0)
        let highJitterOn = runSteady(jitterAmp: 0.005, computeBurst: 0.006, precomputeHeadroom: 0.005)
        #expect(abs(highJitterOn - highJitterOff) < 1e-9)
    }

    @Test func precomputeLatencyTrackerComputesBoundedP75AndResetsCleanly() {
        let tracker = HybridInterpolator.PrecomputeLatencyTracker()
        #expect(tracker.headroomSeconds == 0)
        tracker.record(seconds: 0.003)
        tracker.record(seconds: 0.004)
        tracker.record(seconds: 0.005)
        #expect(tracker.headroomSeconds == 0)  // Needs >= 4 samples.
        tracker.record(seconds: 0.006)
        #expect(abs(tracker.headroomSeconds - 0.005) < 1e-6)
        // Outliers >= 50 ms or NaN are ignored; valid values > 8 ms clamp to 8 ms.
        tracker.record(seconds: .nan)
        tracker.record(seconds: 0.12)
        for _ in 0..<32 { tracker.record(seconds: 0.015) }
        #expect(abs(tracker.headroomSeconds - 0.008) < 1e-6)
        tracker.reset()
        #expect(tracker.headroomSeconds == 0)
    }

    @Test func windowCaptureTimingAnchorsValidMachDisplayTimeAndFallsBackSafely() {
        // Apple Silicon timebase: 125 / 3 ns per tick (24 MHz).
        let secondsPerTick = (125.0 / 3.0) / 1_000_000_000.0
        let expectedDisplay = 100.0
        let displayTicks = UInt64((expectedDisplay / secondsPerTick).rounded())
        let callbackArrival = expectedDisplay + 0.0045
        let anchored = WindowCaptureTiming.resolvedArrival(
            displayTimeInfo: NSNumber(value: displayTicks), callbackArrival: callbackArrival,
            secondsPerTick: secondsPerTick)
        #expect(abs(anchored - expectedDisplay) < 1e-6)

        // Missing or zero info falls back to callback arrival.
        #expect(
            WindowCaptureTiming.resolvedArrival(
                displayTimeInfo: nil, callbackArrival: callbackArrival, secondsPerTick: secondsPerTick)
                == callbackArrival)
        #expect(
            WindowCaptureTiming.resolvedArrival(
                displayTimeInfo: NSNumber(value: UInt64(0)), callbackArrival: callbackArrival,
                secondsPerTick: secondsPerTick) == callbackArrival)

        // Implausible future (> 2 ms ahead) or stale (> 150 ms behind) rejects displayTime cleanly.
        let tooFarAheadTicks = UInt64(((callbackArrival + 0.010) / secondsPerTick).rounded())
        #expect(
            WindowCaptureTiming.resolvedArrival(
                displayTimeInfo: NSNumber(value: tooFarAheadTicks), callbackArrival: callbackArrival,
                secondsPerTick: secondsPerTick) == callbackArrival)
        let tooStaleTicks = UInt64(((callbackArrival - 0.250) / secondsPerTick).rounded())
        #expect(
            WindowCaptureTiming.resolvedArrival(
                displayTimeInfo: NSNumber(value: tooStaleTicks), callbackArrival: callbackArrival,
                secondsPerTick: secondsPerTick) == callbackArrival)
    }

    @Test func windowCaptureStreamConfigurationReflectsEnhancedCadenceAndHDR() {
        let size = InputPreset.qhd1440.size
        let autoEnhanced = WindowCaptureSource.makeStreamConfiguration(
            size: size, sampling: .automatic, resolution: .nativePixels, hdr10: false, enhancedCapture: true)
        #expect(CMTimeCompare(autoEnhanced.minimumFrameInterval, .zero) == 0)
        #expect(autoEnhanced.queueDepth == 4)
        #expect(autoEnhanced.pixelFormat == kCVPixelFormatType_32BGRA)
        #expect(autoEnhanced.captureDynamicRange == .SDR)

        // ABBA OFF restores exact 1/60 + queueDepth 3 baseline.
        let autoLegacy = WindowCaptureSource.makeStreamConfiguration(
            size: size, sampling: .automatic, resolution: .nativePixels, hdr10: false, enhancedCapture: false)
        #expect(CMTimeCompare(autoLegacy.minimumFrameInterval, CMTime(value: 1, timescale: 60)) == 0)
        #expect(autoLegacy.queueDepth == 3)

        // Fixed 30 Hz sampling stays at 1/60 + queueDepth 3 even when enhanced is ON.
        let fixed30 = WindowCaptureSource.makeStreamConfiguration(
            size: size, sampling: .fps30, resolution: .nativePixels, hdr10: false, enhancedCapture: true)
        #expect(CMTimeCompare(fixed30.minimumFrameInterval, CMTime(value: 1, timescale: 60)) == 0)
        #expect(fixed30.queueDepth == 3)

        // Opt-in HDR10 uses Apple's canonical HDR display preset.
        let hdrConfig = WindowCaptureSource.makeStreamConfiguration(
            size: size, sampling: .automatic, resolution: .nativePixels, hdr10: true, enhancedCapture: true)
        #expect(hdrConfig.captureDynamicRange == .hdrCanonicalDisplay)
        #expect(hdrConfig.pixelFormat != kCVPixelFormatType_32BGRA)
        #expect(CMTimeCompare(hdrConfig.minimumFrameInterval, .zero) == 0)
        #expect(hdrConfig.queueDepth == 4)
    }

    @Test func sessionDraftWindowHDRAffectsOnlyWindowAndNotCaptureCard() {
        var cardA = SessionDraft()
        cardA.source = .captureCard
        cardA.colorMode = .hdr10PQ
        var cardB = cardA
        cardB.windowHDR = true
        #expect(!cardA.hasRelevantChanges(comparedTo: cardB))

        var winA = SessionDraft()
        winA.source = .window
        winA.windowSampling = .automatic
        winA.interpolation = .double
        #expect(winA.usesStableWindowCadence == SessionDraft.stableWindowCadenceEnabled)
        #expect(!winA.windowHDR)

        var winB = winA
        winB.windowHDR = true
        #expect(winA.hasRelevantChanges(comparedTo: winB))
        #expect(!winA.canHotReconfigure(to: winB))

        var winC = winB
        winC.hdrDisplayStyle = winB.hdrDisplayStyle == .enhanced ? .reference : .enhanced
        #expect(winB.hasRelevantChanges(comparedTo: winC))
        #expect(winB.canHotReconfigure(to: winC))

        // Capture-card fullscreen keeps .bgr10a2Unorm PQ (linearEDR == false) for 1-refresh Direct-to-Display;
        // composited ScreenCaptureKit fullscreen uses .rgba16Float linearEDR to avoid macOS 27 PQ blackout.
        let cardFS = PreviewContainerPolicy.containerState(
            hdr10Input: true, displayEDRHeadroom: 4.5, immersive: true, referencePQ: false,
            compositedFullscreen: false)
        #expect(cardFS.pqActive && !cardFS.linearEDR)
        let windowFS = PreviewContainerPolicy.containerState(
            hdr10Input: true, displayEDRHeadroom: 4.5, immersive: true, referencePQ: false,
            compositedFullscreen: true)
        #expect(windowFS.pqActive && windowFS.linearEDR)
    }

    @Test func highRefreshPacingExtendsBurstLearningAndOverrunRecoveryTo3xAnd4x() {
        var card = SessionDraft()
        card.source = .captureCard
        card.presentationMode = .responsive

        // Legacy OFF matches exact 2×-only baseline.
        #expect(FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 2, highRefreshPacing: false))
        #expect(!FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 3, highRefreshPacing: false))
        #expect(!FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 4, highRefreshPacing: false))

        // ON extends burst learning to 3× and 4× capture-card responsive sessions without affecting window/steady.
        #expect(FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 2, highRefreshPacing: true))
        #expect(FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 3, highRefreshPacing: true))
        #expect(FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 4, highRefreshPacing: true))
        card.presentationMode = .steady
        #expect(!FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 3, highRefreshPacing: true))
        card.presentationMode = .responsive
        card.source = .window
        #expect(!FrameProcessor.learnsCaptureBursts(settings: card, multiplier: 3, highRefreshPacing: true))

        // Overrun queueDelay subtraction and post-overrun recovery apply to 3× (40→120) and 4× (30→120) when ON,
        // preventing a single transient overrun from inflating selectedDelay for seconds.
        for (multiplier, interval) in [(3, 1.0 / 40.0), (4, 1.0 / 30.0)] {
            var ctrlOff = LivePresentationController(highRefreshPacing: false)
            var ctrlOn = LivePresentationController(highRefreshPacing: true)
            let baseCost = multiplier == 3 ? 0.017 : 0.011
            let overrunCost = interval + 0.005
            let now = 100.0
            for idx in 0..<24 {
                let pts = Double(idx + 1) * interval
                let arrival = now + pts
                let cost = idx == 12 ? overrunCost : baseCost
                let execStart = idx == 13 ? (now + Double(idx) * interval + overrunCost) : arrival
                let ready = execStart + cost
                for isOn in [false, true] {
                    if isOn {
                        let anchor = ctrlOn.anchor(pts: pts, arrival: arrival, interval: interval)
                        var pair = ctrlOn.beginPair(
                            sequence: Int64(idx), pts: pts, anchor: anchor, interval: interval,
                            multiplier: multiplier, bufferedFrames: 1, now: arrival, learnsCaptureBursts: true)
                        _ = pair.frame(
                            pts: pts - Double(multiplier - 1) * interval / Double(multiplier),
                            ready: ready, bufferedFrames: 1)
                        ctrlOn.complete(
                            pair, requiredDelay: pair.requiredDelay, execution: cost, now: ready,
                            inputArrival: arrival)
                    } else {
                        let anchor = ctrlOff.anchor(pts: pts, arrival: arrival, interval: interval)
                        var pair = ctrlOff.beginPair(
                            sequence: Int64(idx), pts: pts, anchor: anchor, interval: interval,
                            multiplier: multiplier, bufferedFrames: 1, now: arrival, learnsCaptureBursts: false)
                        _ = pair.frame(
                            pts: pts - Double(multiplier - 1) * interval / Double(multiplier),
                            ready: ready, bufferedFrames: 1)
                        ctrlOff.complete(
                            pair, requiredDelay: pair.requiredDelay, execution: cost, now: ready,
                            inputArrival: arrival)
                    }
                }
            }
            let ptsFinal = 25.0 * interval
            let arrFinal = now + ptsFinal
            let pairOff = ctrlOff.beginPair(
                sequence: 25, pts: ptsFinal,
                anchor: ctrlOff.anchor(pts: ptsFinal, arrival: arrFinal, interval: interval),
                interval: interval, multiplier: multiplier, bufferedFrames: 1, now: arrFinal,
                learnsCaptureBursts: false)
            let pairOn = ctrlOn.beginPair(
                sequence: 25, pts: ptsFinal,
                anchor: ctrlOn.anchor(pts: ptsFinal, arrival: arrFinal, interval: interval),
                interval: interval, multiplier: multiplier, bufferedFrames: 1, now: arrFinal,
                learnsCaptureBursts: true)
            #expect(pairOn.delay <= pairOff.delay + 0.002)
            #expect(pairOn.delay < interval * 1.55)
        }
    }

    @Test func hybridHighRefreshRoutes1080pTo720pHybridOnlyWhenEnabled() {
        var settings = SessionDraft()
        settings.source = .captureCard
        settings.backend = .automatic

        for mult in [InterpolationStrategy.triple, .quadruple] {
            settings.interpolation = mult
            let plan1080 = ProcessingPlan(
                input: InputPreset.hd1080.size, output: InputPreset.hd1080.size,
                backend: .lowLatency, multiplier: mult.rawValue, spatial: false)
            let plan720 = ProcessingPlan(
                input: InputPreset.hd720.size, output: InputPreset.hd720.size,
                backend: .lowLatency, multiplier: mult.rawValue, spatial: false)
            let plan4K = ProcessingPlan(
                input: InputPreset.uhd4K.size, output: InputPreset.uhd4K.size,
                backend: .frameRateConversion, multiplier: mult.rawValue, spatial: false)

            // OFF keeps legacy 4K/1440p-only routing; ON adds 1080p while leaving 720p native.
            #expect(
                !FrameProcessor.usesHybridHighRefresh(
                    size: InputPreset.hd1080.size, plan: plan1080, settings: settings, highRefreshPacing: false))
            #expect(
                FrameProcessor.usesHybridHighRefresh(
                    size: InputPreset.hd1080.size, plan: plan1080, settings: settings, highRefreshPacing: true))
            #expect(
                !FrameProcessor.usesHybridHighRefresh(
                    size: InputPreset.hd720.size, plan: plan720, settings: settings, highRefreshPacing: true))
            #expect(
                FrameProcessor.usesHybridHighRefresh(
                    size: InputPreset.uhd4K.size, plan: plan4K, settings: settings, highRefreshPacing: false))
            #expect(
                FrameProcessor.usesHybridHighRefresh(
                    size: InputPreset.uhd4K.size, plan: plan4K, settings: settings, highRefreshPacing: true))
        }

        // 4× on 59.94/60 Hz transport must passthrough 60 fps content instead of attempting 240 fps,
        // while keeping 30/29.97 fps content interpolated and restoring legacy OFF parity.
        let tick60 = 1001.0 / 60_000.0
        #expect(
            FrameProcessor.shouldPassthroughHighRefresh(
                deltaSeconds: tick60, schedulingSeconds: nil, transportSeconds: tick60,
                multiplier: 4, inputSize: InputPreset.uhd4K.size, source: .captureCard,
                contentMode: .automatic, hybridQuality: .hd1080, highRefreshPacing: true))
        #expect(
            !FrameProcessor.shouldPassthroughHighRefresh(
                deltaSeconds: 2.0 * tick60, schedulingSeconds: nil, transportSeconds: tick60,
                multiplier: 4, inputSize: InputPreset.uhd4K.size, source: .captureCard,
                contentMode: .automatic, hybridQuality: .hd1080, highRefreshPacing: true))
        #expect(
            !FrameProcessor.shouldPassthroughHighRefresh(
                deltaSeconds: tick60, schedulingSeconds: nil, transportSeconds: tick60,
                multiplier: 4, inputSize: InputPreset.uhd4K.size, source: .captureCard,
                contentMode: .automatic, hybridQuality: .hd1080, highRefreshPacing: false))

        // 3×/4× extend repeated-transport & harmonic cadence protection and triple-buffered in-flight limit.
        settings.interpolation = .quadruple
        #expect(settings.preservesRepeatedTransportCadence(highRefreshPacing: true))
        #expect(!settings.preservesRepeatedTransportCadence(highRefreshPacing: false))
        #expect(PipelineSession.usesAdaptiveHarmonicRate(for: settings, highRefreshPacing: true))
        #expect(!PipelineSession.usesAdaptiveHarmonicRate(for: settings, highRefreshPacing: false))
        #expect(FrameMailbox.maximumInFlight(multiplier: 2, highRefreshPacing: true) == 2)
        #expect(FrameMailbox.maximumInFlight(multiplier: 3, highRefreshPacing: true) == 3)
        #expect(FrameMailbox.maximumInFlight(multiplier: 4, highRefreshPacing: true) == 3)
        #expect(FrameMailbox.maximumInFlight(multiplier: 4, highRefreshPacing: false) == 2)
    }

    @Test func sixtyToOneTwentyHighRefreshSizingAndHoldDefaultAreOrthogonal() {
        var draft = SessionDraft()
        draft.source = .captureCard
        draft.interpolation = .double
        draft.hybridQuality = .hd1080
        draft.allowSixtyToOneTwenty = false

        // Canonical 4K/1080p 30→60 stays false; 120 Hz transport and opt-in <=1080p / fast720 return true.
        #expect(
            !SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.uhd4K.size, transportIs120Hz: false, envOverride: nil))
        #expect(
            !SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.hd1080.size, transportIs120Hz: false, envOverride: nil))
        #expect(
            SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.qhd1440.size, transportIs120Hz: true, envOverride: nil))
        #expect(
            SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.hd1080.size, transportIs120Hz: true, envOverride: nil))

        draft.allowSixtyToOneTwenty = true
        #expect(
            SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.hd1080.size, transportIs120Hz: false, envOverride: nil))
        #expect(
            !SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.uhd4K.size, transportIs120Hz: false, envOverride: nil))
        draft.hybridQuality = .fast720
        #expect(
            SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.uhd4K.size, transportIs120Hz: false, envOverride: nil))
        #expect(
            !SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.hd1080.size, transportIs120Hz: false, envOverride: false))
        draft.source = .window
        #expect(
            !SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: draft, inputSize: InputPreset.hd1080.size, transportIs120Hz: true, envOverride: true))

        // Queue limits expand for 60→120 only when highRefreshSizing is ON.
        #expect(
            FrameMailbox.maximumInFlight(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: true, highRefreshSizing: true) == 3)
        #expect(
            FrameMailbox.maximumInFlight(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: true, highRefreshSizing: false) == 2)
        #expect(
            FrameMailbox.maximumInFlight(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: false, highRefreshSizing: true) == 2)

        let mbOn = FrameMailbox(traceEnabled: false, presentationRunLimit: nil)
        let genOn = UUID()
        mbOn.begin(genOn)
        mbOn.configureAudioSynchronization(
            genOn, enabled: false, highRefreshMultiplier: 2, highRefreshPacing: true,
            sixtyToOneTwenty: true, highRefreshSizing: true)
        #expect(mbOn.configuredQueueLimits == (maxInFlight: 3, timelineCapacity: 16))

        let mbOff = FrameMailbox(traceEnabled: false, presentationRunLimit: nil)
        let genOff = UUID()
        mbOff.begin(genOff)
        mbOff.configureAudioSynchronization(
            genOff, enabled: false, highRefreshMultiplier: 2, highRefreshPacing: true,
            sixtyToOneTwenty: true, highRefreshSizing: false)
        #expect(mbOff.configuredQueueLimits == (maxInFlight: 2, timelineCapacity: 8))

        let expectedHoldDefault = ProcessInfo.processInfo.environment["PLAYGLIDE_HOLD_FOLLOWS_60_TO_120"] != "0"
        #expect(PipelineSession.holdFollowsSixtyToOneTwenty == expectedHoldDefault)
    }

    @Test func highRefreshActiveScanoutDrainRecoversSustainedBacklogWithoutDroppingOriginalsOrTouchingSixtyFPS() throws
    {
        let size = VideoSize(width: 64, height: 36)
        let pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
        let pixels = CVReadOnlyPixelBuffer(try pool.makeMutable())
        let refresh = 1.0 / 120.0

        func makeTimedFrame(
            gen: UUID, seq: Int64, pts: Double, outputInterval: Double, generated: Bool, deadline: Double
        ) -> PresentationFrame {
            let cmPTS = CMTime(seconds: pts, preferredTimescale: 120_000)
            let cmDur = CMTime(seconds: outputInterval, preferredTimescale: 120_000)
            let video = VideoFrame(
                pixelBuffer: pixels, presentationTime: cmPTS, duration: cmDur, sequence: seq, arrivalTime: pts)
            let pair = LivePairTiming(
                sequence: seq, sourcePTS: pts, anchor: pts, interval: outputInterval * 2, multiplier: 2,
                probe: false, evaluate: false, bootstrap: false, delay: 0.016,
                resumesAfterHold: false, learnsCaptureBursts: false, requiredDelay: 0.012)
            let timing = LiveFrameTiming(
                pair: pair, deadline: deadline, requiredDelay: 0.012, queuePolicy: .ordered)
            return PresentationFrame(
                generation: gen, video: video, original: video, generated: generated, outputSize: size,
                spatial: false, presentationDelay: 0.016, displayIntervalHint: outputInterval,
                readyTime: deadline - 0.002, timing: timing)
        }

        func runScenario(outputInterval: Double, drainEnabled: Bool) -> (
            stats: PipelineStatistics, drainSteps: [Int], droppedOriginal: Bool, events: [FrameTraceEvent]
        ) {
            let mb = FrameMailbox(
                traceEnabled: true, presentationRunLimit: nil, highRefreshScanoutDrain: drainEnabled)
            let gen = UUID()
            mb.begin(gen)
            var t = 10.0
            var drainSteps: [Int] = []
            var droppedOriginal = false
            for step in 0..<8 {
                let target = t + refresh
                // Alternate real (even) and generated (odd) frames at exact outputInterval.
                let isGen = step.isMultiple(of: 2) == false
                let f = makeTimedFrame(
                    gen: gen, seq: Int64(step), pts: t, outputInterval: outputInterval, generated: isGen, deadline: t)
                mb.enqueue(f, countGenerated: isGen)
                if let sel = mb.next(now: t, refreshInterval: refresh, observedAt: t, target: target) {
                    if let sub = mb.preparePreviewSubmission(sel, at: t + 0.0005, encodingStarted: t, reused: false),
                        let attempt = sub.attempt
                    {
                        // Simulate sustained +1 refresh (+8.33 ms) backlog starting at step 0.
                        mb.recordPresentation(
                            sel, at: target + refresh, submittedAt: t + 0.0005, attempt: attempt, target: target)
                    }
                } else {
                    if !isGen { droppedOriginal = true }
                    drainSteps.append(step)
                    // Simulate pre-drain in-flight submission arriving late AFTER drain; must NOT re-arm.
                    let stale = makeTimedFrame(
                        gen: gen, seq: 999, pts: t - refresh, outputInterval: outputInterval,
                        generated: true, deadline: t - refresh)
                    mb.recordPresentation(
                        stale, at: target + refresh, submittedAt: t - 0.002, attempt: .first, target: target)
                }
                t += outputInterval
            }
            let stats = mb.snapshot()
            let events = mb.frameTrace(gen)
            mb.finish(gen)
            return (stats, drainSteps, droppedOriginal, events)
        }

        // 120 fps @ 120 Hz with drain ON: 3 late frames (steps 0,1,2) arm drain; step 3 (generated) is skipped.
        // The stale pre-drain late presentation at step 3 is ignored, so the 2nd drain waits for 3 fresh
        // post-drain late frames (steps 4,5,6) and triggers on step 7 (generated).
        let on120 = runScenario(outputInterval: refresh, drainEnabled: true)
        #expect(on120.stats.activeScanoutDrains == 2)
        #expect(on120.drainSteps == [3, 7])
        #expect(!on120.droppedOriginal)
        #expect(on120.events.contains(where: { $0.kind == .discarded }))

        // 120 fps @ 120 Hz with drain OFF: exact legacy behavior (0 active drains).
        let off120 = runScenario(outputInterval: refresh, drainEnabled: false)
        #expect(off120.stats.activeScanoutDrains == 0)
        #expect(off120.drainSteps.isEmpty)

        // 60 fps @ 120 Hz: NEVER actively drains even under late scanout offsets.
        let on60 = runScenario(outputInterval: 1.0 / 60.0, drainEnabled: true)
        #expect(on60.stats.activeScanoutDrains == 0)
        #expect(on60.drainSteps.isEmpty)
    }

    @Test func dynamicEDRHeadroomAlignsPeakLuminanceAndTightensSDRHeadroom() {
        // MPG321UX OLED (potEDR=4.555): stays at 500 nits / headroom 5.0 and ignores curEDR jitter.
        let mpgA = PreviewContainerPolicy.containerState(
            hdr10Input: true, displayEDRHeadroom: 2.28, immersive: true, referencePQ: false,
            potentialEDRHeadroom: 4.555, dynamicEDRHeadroom: true)
        let mpgB = PreviewContainerPolicy.containerState(
            hdr10Input: true, displayEDRHeadroom: 3.10, immersive: true, referencePQ: false,
            potentialEDRHeadroom: 4.555, dynamicEDRHeadroom: true)
        #expect(mpgA == mpgB)
        #expect(!PreviewLayerContainerState.needsLayerUpdate(from: mpgA, to: mpgB))
        #expect(
            PreviewContainerPolicy.resolvedEDRPeakLuminance(
                hdr10Content: mpgA.hdr10Content, referencePQ: mpgA.referencePQ,
                potentialHeadroomHalfSteps: mpgA.potentialHeadroomHalfSteps, dynamicEnabled: true) == 500.0)
        #expect(
            PreviewContainerPolicy.resolvedContentsHeadroom(
                wantsEDR: true, hdr10Content: mpgA.hdr10Content, referencePQ: mpgA.referencePQ,
                potentialHeadroomHalfSteps: mpgA.potentialHeadroomHalfSteps, dynamicEnabled: true) == 5.0)
        #expect(!mpgA.linearEDR)  // preserves fullscreen .bgr10a2Unorm PQ 1-refresh scanout

        // Peak-1000 OLED (10.0) and XDR (16.0) unlock 1000 nits / headroom 10.0 in .enhanced.
        for pot in [10.0, 16.0] {
            let s = PreviewContainerPolicy.containerState(
                hdr10Input: true, displayEDRHeadroom: pot, immersive: true, referencePQ: false,
                potentialEDRHeadroom: pot, dynamicEDRHeadroom: true)
            #expect(
                PreviewContainerPolicy.resolvedEDRPeakLuminance(
                    hdr10Content: s.hdr10Content, referencePQ: s.referencePQ,
                    potentialHeadroomHalfSteps: s.potentialHeadroomHalfSteps, dynamicEnabled: true) == 1000.0)
            #expect(
                PreviewContainerPolicy.resolvedContentsHeadroom(
                    wantsEDR: true, hdr10Content: s.hdr10Content, referencePQ: s.referencePQ,
                    potentialHeadroomHalfSteps: s.potentialHeadroomHalfSteps, dynamicEnabled: true) == 10.0)
        }

        // SDR-in-PQ/EDR tightens contentsHeadroom to 1.0 and peak luminance to 100 nits.
        let sdrPQ = PreviewContainerPolicy.containerState(
            hdr10Input: false, displayEDRHeadroom: 2.28, immersive: true, referencePQ: false,
            potentialEDRHeadroom: 4.555, dynamicEDRHeadroom: true)
        #expect(
            PreviewContainerPolicy.resolvedEDRPeakLuminance(
                hdr10Content: sdrPQ.hdr10Content, referencePQ: sdrPQ.referencePQ,
                potentialHeadroomHalfSteps: sdrPQ.potentialHeadroomHalfSteps, dynamicEnabled: true) == 100.0)
        #expect(
            PreviewContainerPolicy.resolvedContentsHeadroom(
                wantsEDR: true, hdr10Content: sdrPQ.hdr10Content, referencePQ: sdrPQ.referencePQ,
                potentialHeadroomHalfSteps: sdrPQ.potentialHeadroomHalfSteps, dynamicEnabled: true) == 1.0)
        #expect(PreviewLayerContainerState.needsLayerUpdate(from: mpgA, to: sdrPQ))

        // Rollback switch OFF restores exact legacy 500/1000 nits and 5.0/10.0 headroom even for SDR-in-PQ.
        let sdrLegacy = PreviewContainerPolicy.containerState(
            hdr10Input: false, displayEDRHeadroom: 2.28, immersive: true, referencePQ: false,
            potentialEDRHeadroom: 4.555, dynamicEDRHeadroom: false)
        #expect(
            PreviewContainerPolicy.resolvedEDRPeakLuminance(
                hdr10Content: sdrLegacy.hdr10Content, referencePQ: sdrLegacy.referencePQ,
                potentialHeadroomHalfSteps: sdrLegacy.potentialHeadroomHalfSteps, dynamicEnabled: false) == 500.0)
        #expect(
            PreviewContainerPolicy.resolvedContentsHeadroom(
                wantsEDR: true, hdr10Content: sdrLegacy.hdr10Content, referencePQ: sdrLegacy.referencePQ,
                potentialHeadroomHalfSteps: sdrLegacy.potentialHeadroomHalfSteps, dynamicEnabled: false) == 5.0)
        #expect(
            PreviewContainerPolicy.resolvedContentsHeadroom(
                wantsEDR: true, hdr10Content: false, referencePQ: true,
                potentialHeadroomHalfSteps: 0, dynamicEnabled: false) == 10.0)
    }

    @Test func preVTAndColdStartSwitchesAreDefaultOnAndFirstOutputHandlerFiresOnce() throws {
        #expect(HybridInterpolator.asyncForwardLowEnabled)
        #expect(PipelineSession.preconfigureOnStartEnabled)
        #expect(PreviewImageRenderer.trimPrewarmPSOEnabled)
        #expect(CaptureAudioMonitor.audioSafetyDecayEnabled)

        let mailbox = FrameMailbox()
        let gen = UUID()
        mailbox.begin(gen)
        let fireCount = Mutex(0)
        mailbox.setFirstOutputHandler { id in
            if id == gen {
                fireCount.withLock { $0 += 1 }
            }
        }
        var rawPB: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            nil, 64, 64, kCVPixelFormatType_32BGRA, nil, &rawPB)
        #expect(status == kCVReturnSuccess)
        let pb = try #require(rawPB)
        let ro = CVReadOnlyPixelBuffer(unsafeBuffer: pb)
        let size = VideoSize(width: 64, height: 64)
        for seq in 0..<3 {
            let video = VideoFrame(
                pixelBuffer: ro,
                presentationTime: CMTime(value: Int64(seq), timescale: 60),
                duration: CMTime(value: 1, timescale: 60),
                sequence: Int64(seq), arrivalTime: 1.0 + Double(seq) * 0.016)
            let pf = PresentationFrame(
                generation: gen, video: video, original: video, generated: false,
                outputSize: size, spatial: false, presentationDelay: 0, readyTime: 1.0 + Double(seq) * 0.016)
            mailbox.enqueue(pf)
        }
        #expect(fireCount.withLock { $0 } == 1)
    }

    @Test func captureClockScalesThresholdsFor120HzWhilePreserving60HzParity() {
        #expect(CaptureClock.scaledHighRefreshThresholdsEnabled)
        let iv120 = 1001.0 / 120000.0
        var clkScaled = CaptureClock(scaledHighRefreshThresholds: true)
        var clkLegacy = CaptureClock(scaledHighRefreshThresholds: false)
        var pts = 0.0
        var scaledStepAt = -1
        var legacyStepAt = -1
        var prevScaled = 0.0
        var prevLegacy = 0.0
        let stepAt = 200
        let step = iv120
        for i in 0..<320 {
            let saw = (Double(i % 15) / 14.0 * 2.0 - 1.0) * 0.0035
            let jump = i >= stepAt ? step : 0.0
            let arr = 10.0 + pts + saw + jump
            let aS = clkScaled.anchor(pts: pts, arrival: arr, interval: iv120)
            let aL = clkLegacy.anchor(pts: pts, arrival: arr, interval: iv120)
            if i > 0 {
                let dS = aS - prevScaled
                let dL = aL - prevLegacy
                if i < stepAt {
                    #expect(abs(dS - iv120) < 0.002, "No false re-anchors on 120 Hz ±3.5 ms sawtooth")
                } else {
                    if scaledStepAt == -1 && dS > iv120 * 1.5 { scaledStepAt = i - stepAt }
                    if legacyStepAt == -1 && dL > iv120 * 1.5 { legacyStepAt = i - stepAt }
                }
            }
            prevScaled = aS
            prevLegacy = aL
            pts += iv120
        }
        #expect(scaledStepAt >= 0 && scaledStepAt <= 4)
        #expect(legacyStepAt == -1)

        // Exact bit-for-bit parity at 60 Hz and 30 Hz.
        for iv in [1001.0 / 60000.0, 1001.0 / 30000.0] {
            var a = CaptureClock(scaledHighRefreshThresholds: false)
            var b = CaptureClock(scaledHighRefreshThresholds: true)
            var t = 0.0
            for i in 0..<400 {
                let saw = (Double(i % 15) / 14.0 * 2.0 - 1.0) * 0.008
                let jump = i >= 200 ? 0.018 : 0.0
                let arr = 10.0 + t + saw + jump
                #expect(
                    a.anchor(pts: t, arrival: arr, interval: iv).bitPattern
                        == b.anchor(pts: t, arrival: arr, interval: iv).bitPattern)
                t += iv
            }
        }
    }

    @Test func audioSyncStartLeadAndCompactAudioDelayFloorRespectRollback() {
        var legacyCtrl = AudioSyncController()
        var steadyCtrl = AudioSyncController()
        let anchor = AudioVideoAnchor(
            time: CMTime(seconds: 100.0, preferredTimescale: 60_000), hostTime: 10.0, revision: 1)
        let aLegacy = legacyCtrl.update(
            anchor: anchor, playbackTime: .zero, now: 10.0, startLead: AudioSyncController.startLead)
        let aSteady = steadyCtrl.update(
            anchor: anchor, playbackTime: .zero, now: 10.0, startLead: AudioSyncController.steadyStartLead)
        guard case .align(let tL, let hL) = aLegacy, case .align(let tS, let hS) = aSteady else {
            Issue.record("Expected .align actions for both controllers")
            return
        }
        #expect(abs((hL - 10.0) - 0.020) < 1e-9)
        #expect(abs((hS - 10.0) - 0.010) < 1e-9)
        #expect(abs((tL.seconds - tS.seconds) - 0.010) < 1e-6)

        // Compact audio floor ON vs OFF rollback parity.
        #expect(PresentationMode.responsive.audioVideoDelayFloor(multiplier: 1, compactAudioFloor: true) == 0.0)
        #expect(PresentationMode.responsive.audioVideoDelayFloor(multiplier: 1, compactAudioFloor: false) == 0.008)
        #expect(
            abs(
                PresentationMode.responsive.audioVideoDelayFloor(
                    multiplier: 2, contentInterval: 1001.0 / 60000.0, compactAudioFloor: true) - 0.016) < 1e-9)
        #expect(
            abs(
                PresentationMode.responsive.audioVideoDelayFloor(
                    multiplier: 2, contentInterval: 1001.0 / 60000.0, compactAudioFloor: false) - 0.022) < 1e-9)
        #expect(
            abs(
                PresentationMode.responsive.audioVideoDelayFloor(
                    multiplier: 2, contentInterval: 1001.0 / 30000.0, compactAudioFloor: true) - 0.022) < 1e-9)
        #expect(PresentationMode.steady.audioVideoDelayFloor(multiplier: 1, compactAudioFloor: true) == 0.080)
    }
}
