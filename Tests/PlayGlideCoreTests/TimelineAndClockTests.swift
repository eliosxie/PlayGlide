import CoreMedia
import Foundation
import Testing

@testable import PlayGlide

/// Pure timing logic: no capture device, GPU, or display is required.
struct TimelineAndClockTests {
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
}
