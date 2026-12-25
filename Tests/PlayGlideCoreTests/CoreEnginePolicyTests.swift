import CoreGraphics
import CoreMedia
import Foundation
import Testing

@testable import PlayGlide

@Suite struct CoreEnginePolicyTests {
    @Test(arguments: [-0.0003, 0.0003])
    func audioSyncStaysBoundedAcrossTenMinutesOfClockDrift(_ drift: Double) {
        var controller = AudioSyncController()
        let anchor = AudioVideoAnchor(
            time: CMTime(seconds: 100.0, preferredTimescale: 60_000), hostTime: 10.0, revision: 1)
        guard
            case .align(let aligned, let startHost) = controller.update(
                anchor: anchor, playbackTime: .zero, now: 10.0)
        else {
            Issue.record("Expected initial alignment")
            return
        }
        var playback = aligned.seconds
        var lastHost = startHost
        var rate: Double = 1.0
        var maxAbsError = 0.0
        for step in 1...1200 {
            let now = 10.0 + Double(step) * 0.5
            let dt = now - lastHost
            lastHost = now
            playback += dt * rate * (1.0 + drift)
            let action = controller.update(
                anchor: anchor,
                playbackTime: CMTime(seconds: playback, preferredTimescale: 1_000_000_000),
                now: now,
                slewEntryThreshold: 0.015,
                slewExitThreshold: 0.004)
            if case .align = action {
                Issue.record("Unexpected realignment during gentle clock drift")
            }
            if case .rate(let nextRate) = action {
                rate = Double(nextRate)
            }
            if let err = controller.errorSeconds {
                maxAbsError = max(maxAbsError, abs(err))
            }
        }
        #expect(maxAbsError < 0.030)
    }

    @Test func audioSyncDeadbandSuppressesScanoutQuantizationAndTransientDips() {
        var controller = AudioSyncController()
        let anchor = AudioVideoAnchor(
            time: CMTime(seconds: 50.0, preferredTimescale: 60_000), hostTime: 5.0, revision: 1)
        guard
            case .align(let aligned, let startHost) = controller.update(
                anchor: anchor, playbackTime: .zero, now: 5.0)
        else {
            Issue.record("Expected initial align")
            return
        }
        for step in 1...60 {
            let now = startHost + Double(step) * 0.1
            // ±8.33 ms scanout quantization + brief 30 ms dip stay well inside 45 ms hardware deadband.
            let jitter = (step.isMultiple(of: 2) ? 0.0083 : -0.0083) + (step == 20 ? -0.030 : 0.0)
            let playback = aligned.seconds + (now - startHost) + jitter
            let action = controller.update(
                anchor: anchor,
                playbackTime: CMTime(seconds: playback, preferredTimescale: 1_000_000_000),
                now: now,
                slewEntryThreshold: 0.045,
                slewExitThreshold: 0.010)
            if case .rate = action { Issue.record("Unexpected slew inside 45 ms deadband") }
            if case .align = action { Issue.record("Unexpected align inside 45 ms deadband") }
        }
    }

    @Test func audioBufferQueueSeparatesPlayedHistoryEvictionFromUnplayedOverflow() {
        var queue = AudioBufferQueue<Int>(capacity: 64, maximumDuration: 0.10)
        let pktDur = CMTime(value: 480, timescale: 48_000)
        var totalDropped = 0
        var totalEvicted = 0
        for i in 0..<25 {
            let res = queue.append(
                time: CMTime(value: Int64(i * 480), timescale: 48_000),
                duration: pktDur, payload: i,
                committedBeforeSequence: Int64(max(0, i - 2)))
            totalDropped += res.dropped
            totalEvicted += res.evictedHistory
        }
        #expect(totalDropped == 0)
        #expect(totalEvicted > 0)

        // Discontinuity resets queue and counts only uncommitted items as dropped.
        let jump = queue.append(
            time: CMTime(value: 48_000 * 2, timescale: 48_000),
            duration: pktDur, payload: 999,
            committedBeforeSequence: 20)
        #expect(jump.reset)
        #expect(jump.dropped > 0)
        #expect(jump.evictedHistory > 0)
    }

    @Test func contentCadenceInterpolationPlacementsAndDynamicSwitchesMatchSpec() {
        let prev = CMTime(value: 0, timescale: 30)
        let curr = CMTime(value: 1, timescale: 30)
        let p2 = ContentCadence.interpolationPlacements(
            previous: prev, current: curr, multiplier: 2, hitchPeriod: nil)
        let p3 = ContentCadence.interpolationPlacements(
            previous: prev, current: curr, multiplier: 3, hitchPeriod: nil)
        let p4 = ContentCadence.interpolationPlacements(
            previous: prev, current: curr, multiplier: 4, hitchPeriod: nil)
        #expect(p2.count == 1 && abs(p2[0].phase - 0.5) < 1e-6)
        #expect(p3.count == 2 && abs(p3[0].phase - (1.0 / 3.0)) < 1e-5 && abs(p3[1].phase - (2.0 / 3.0)) < 1e-5)
        #expect(p4.count == 3 && abs(p4[0].phase - 0.25) < 1e-6 && abs(p4[2].phase - 0.75) < 1e-6)

        // Confirm hitch period produces full interpolated placements across a 3-tick frame drop.
        let hitchPrev = CMTime(value: 0, timescale: 60)
        let hitchCurr = CMTime(value: 3, timescale: 60)
        let hitchPlaced = ContentCadence.interpolationPlacements(
            previous: hitchPrev, current: hitchCurr, multiplier: 2,
            hitchPeriod: CMTime(value: 2, timescale: 60))
        #expect(hitchPlaced.count == 1)
    }

    @Test func thermalOverloadControllerAppliesHysteresisAndExponentialBackoff() {
        var ctrl = ThermalOverloadController()
        // Thermal .serious triggers immediately and requires 5 s calm exit.
        let s1 = ctrl.shouldUseFastScale(thermalState: .serious, now: 10.0, enabled: true)
        let s2 = ctrl.shouldUseFastScale(thermalState: .nominal, now: 12.0, enabled: true)
        let s3 = ctrl.shouldUseFastScale(thermalState: .nominal, now: 17.1, enabled: true)
        #expect(s1 && s2 && !s3)

        // Sustained execution overload triggers soft downshift with 10 -> 20 -> 40 -> 60 s backoff.
        let iv = 1.0 / 30.0
        for i in 0..<8 {
            ctrl.record(
                execution: iv * 0.90, interval: iv, usedFastScale: false,
                thermalState: .nominal, now: 20.0 + Double(i) * iv, enabled: true)
        }
        let s4 = ctrl.shouldUseFastScale(thermalState: .nominal, now: 21.0, enabled: true)
        let s5 = ctrl.shouldUseFastScale(thermalState: .critical, now: 22.0, enabled: false)
        #expect(s4 && !s5)

        var backoffCtrl = ThermalOverloadController()
        for i in 0..<8 {
            backoffCtrl.record(
                execution: iv * 0.90, interval: iv, usedFastScale: false,
                thermalState: .nominal, now: 100.0 + Double(i) * iv, enabled: true)
        }
        let t1 = 100.0 + 8.0 * iv
        // First probe opens after 10 s.
        let p1Hold = backoffCtrl.shouldUseFastScale(thermalState: .nominal, now: t1 + 9.0, enabled: true)
        let p1Open = backoffCtrl.shouldUseFastScale(thermalState: .nominal, now: t1 + 10.5, enabled: true)
        #expect(p1Hold && !p1Open)
        backoffCtrl.record(
            execution: iv * 0.90, interval: iv, usedFastScale: false,
            thermalState: .nominal, now: t1 + 10.5, enabled: true)
        // Second probe strictly backs off to 20 s.
        let p2Hold = backoffCtrl.shouldUseFastScale(thermalState: .nominal, now: t1 + 29.0, enabled: true)
        let p2Open = backoffCtrl.shouldUseFastScale(thermalState: .nominal, now: t1 + 31.0, enabled: true)
        #expect(p2Hold && !p2Open)
    }

    @Test func fastPanGuardAndAdaptiveFlowScaleEnforceHysteresisAndCooldown() {
        var guardState = FastPanGuard()
        let calm = FastPanGuard.Metrics(p50: 0.01, p75: 0.02, p80: 0.02, coherence: 0.9, sampleCount: 100)
        let whip = FastPanGuard.Metrics(p50: 0.06, p75: 0.08, p80: 0.09, coherence: 0.95, sampleCount: 100)
        let gOff = guardState.evaluate(metrics: whip, enabled: false)
        let gOn = guardState.evaluate(metrics: whip, enabled: true)
        let gCalm = guardState.evaluate(metrics: calm, enabled: true)
        #expect(!gOff && gOn && !gCalm)

        var flowScale = AdaptiveFlowScaleController()
        let mid = FastPanGuard.Metrics(p50: 0.04, p75: 0.06, p80: 0.072, coherence: 0.92, sampleCount: 100)
        let fOn = flowScale.evaluate(metrics: mid, enabled: true, preSwitched: false, stabilize: true)
        let fHold = flowScale.evaluate(metrics: calm, enabled: true, preSwitched: false, stabilize: true)
        let fOff = flowScale.evaluate(metrics: calm, enabled: true, preSwitched: true, stabilize: true)
        #expect(fOn && fHold && !fOff && !flowScale.allowsPreSwitch)
        _ = flowScale.evaluate(metrics: calm, enabled: true, preSwitched: false, stabilize: true)
        _ = flowScale.evaluate(metrics: calm, enabled: true, preSwitched: false, stabilize: true)
        let cooldownStillActive = !flowScale.allowsPreSwitch
        _ = flowScale.evaluate(metrics: calm, enabled: true, preSwitched: false, stabilize: true)
        #expect(cooldownStillActive && flowScale.allowsPreSwitch)
    }

    @Test func windowGeometryAndTimestampTrackerPreserveContracts() throws {
        let geometry = try #require(
            WindowFrameGeometry(
                size: VideoSize(width: 2560, height: 1440),
                contentRect: CGRect(x: 0, y: 0, width: 1280, height: 720),
                scaleFactor: 2.0))
        let fitted = geometry.fittedRect(output: VideoSize(width: 3840, height: 2160))
        #expect(fitted.width == 3840 && fitted.height == 2160)

        var tracker = WindowTimestampTracker()
        let a1 = tracker.accepts(CMTime(seconds: 10.0, preferredTimescale: 600))
        let a2 = tracker.accepts(CMTime(seconds: 10.0, preferredTimescale: 600))
        let a3 = tracker.accepts(CMTime(seconds: 10.1, preferredTimescale: 600))
        #expect(a1 && !a2 && a3)
        let epochBefore = tracker.epoch
        // Sustained rollback (>0.25 s backward, then forward) advances epoch once.
        let r1 = tracker.accepts(CMTime(seconds: 1.0, preferredTimescale: 600))
        let r2 = tracker.accepts(CMTime(seconds: 1.05, preferredTimescale: 600))
        #expect(!r1 && r2 && tracker.epoch == epochBefore + 1)
    }

    @Test func livePresentationControllerScratchQuantilesMatchSteadyLearning() {
        var ctrl = LivePresentationController(highRefreshPacing: true)
        let iv = 1001.0 / 30000.0
        for i in 0..<40 {
            let pts = Double(i) * iv
            let arr = 10.0 + pts + Double((i % 5) - 2) * 0.001
            let anchor = ctrl.anchor(pts: pts, arrival: arr, interval: iv)
            let pair = ctrl.beginPair(
                sequence: Int64(i), pts: pts, anchor: anchor, interval: iv,
                multiplier: 2, bufferedFrames: 1, now: arr, learnsCaptureBursts: true)
            ctrl.complete(
                pair, requiredDelay: 0.022 + Double(i % 4) * 0.002, execution: 0.015,
                now: arr + 0.015, inputArrival: arr)
        }
        #expect(ctrl.hasLearnedDelay)
        #expect(ctrl.sampleCount >= 8)
    }

    @Test func fastPanThresholdAlignmentAndVTSkipFloorContracts() {
        #expect(FastPanGuardPolicy.alignThresholdEnabled)
        #expect(FastPanGuardPolicy.enterPanRatio == 0.068)
        #expect(FastPanGuardPolicy.exitPanRatio == 0.050)
        #expect(FastPanGuardPolicy.enterPanRatio(aligned: false) == 0.075)
        #expect(FastPanGuardPolicy.exitPanRatio(aligned: false) == 0.055)
        #expect(FrameProcessor.fastPanSkipVTEnabled)

        var guardState = FastPanGuard()
        guardState.alignThresholdOverride = true
        let brisk = FastPanGuard.Metrics(p50: 0.04, p75: 0.058, p80: 0.067, coherence: 0.95, sampleCount: 1500)
        let whip69 = FastPanGuard.Metrics(p50: 0.05, p75: 0.062, p80: 0.069, coherence: 0.95, sampleCount: 1500)
        let whip73 = FastPanGuard.Metrics(p50: 0.055, p75: 0.066, p80: 0.073, coherence: 0.95, sampleCount: 1500)
        let calm = FastPanGuard.Metrics(p50: 0.02, p75: 0.03, p80: 0.048, coherence: 0.95, sampleCount: 1500)
        let aBrisk = guardState.evaluate(metrics: brisk, enabled: true)
        let aWhip69 = guardState.evaluate(metrics: whip69, enabled: true)
        let aWhip73 = guardState.evaluate(metrics: whip73, enabled: true)
        let aCalm = guardState.evaluate(metrics: calm, enabled: true)
        #expect(!aBrisk && aWhip69 && aWhip73 && !aCalm)
        guardState.alignThresholdOverride = false
        let lWhip69 = guardState.evaluate(metrics: whip69, enabled: true)
        let lWhip73 = guardState.evaluate(metrics: whip73, enabled: true)
        #expect(!lWhip69 && !lWhip73)

        // Full-scale floor guards selectedDelay against collapsing during fast VT-skip pairs.
        var ctrl = LivePresentationController(highRefreshPacing: true)
        let iv = 1001.0 / 30000.0
        for i in 0..<8 {
            let pts = Double(i) * iv
            let arr = 10.0 + pts
            let anchor = ctrl.anchor(pts: pts, arrival: arr, interval: iv)
            let pair = ctrl.beginPair(
                sequence: Int64(i), pts: pts, anchor: anchor, interval: iv,
                multiplier: 2, bufferedFrames: 1, now: arr, learnsCaptureBursts: true)
            if i < 7 { #expect(!ctrl.hasFullScaleFloor) }
            ctrl.complete(
                pair, requiredDelay: 0.028, execution: 0.020, now: arr + 0.020, inputArrival: arr)
        }
        #expect(ctrl.hasFullScaleFloor)
        var lastDelay = 0.0
        for i in 8..<20 {
            let pts = Double(i) * iv
            let arr = 10.0 + pts
            let anchor = ctrl.anchor(pts: pts, arrival: arr, interval: iv)
            let pair = ctrl.beginPair(
                sequence: Int64(i), pts: pts, anchor: anchor, interval: iv,
                multiplier: 2, bufferedFrames: 1, now: arr, learnsCaptureBursts: true)
            ctrl.complete(
                pair, requiredDelay: 0.004, execution: 0.003, now: arr + 0.003,
                inputArrival: arr, reducedLatencyScale: true)
            lastDelay = pair.delay
        }
        #expect(lastDelay >= 0.027)
    }
}
