import CoreVideo
import Testing

@testable import PlayGlide

struct MotionWaitTests {
    @Test(arguments: [0.0, 0.001])
    func timeoutSurvivesWorkerCompletion(budget: Double) async {
        let gate = AsyncStream<Void>.makeStream()
        let handle = HybridInterpolator.MotionEstimationHandle { _ in
            for await _ in gate.stream {}
        }
        let snapshot = await handle.wait(budget: budget)
        gate.continuation.finish()
        _ = await handle.value

        // Both snapshots have no field, but only the first wait ran out of budget.
        #expect(handle.isFinished)
        #expect(snapshot.timedOut)
        #expect(snapshot.fields == nil)
        let completed = await handle.wait(budget: budget)
        #expect(!completed.timedOut)
        #expect(completed.fields == nil)
    }

    @Test func adaptiveFlowScaleSupports16By9HD1080InputsOnly() {
        let low1056 = HybridInterpolator.alignedHD1080Size
        let low1080 = InputPreset.hd1080.size
        let low720 = HybridInterpolator.adaptiveFlowScaleSize

        // 4K, 1440p, and 1080p in 2x hd1080 with hardware ME all qualify (both macOS 27 1056p and macOS 26 1080p).
        #expect(
            HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.uhd4K.size, low: low1056, multiplier: 2, motionEnabled: true))
        #expect(
            HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.qhd1440.size, low: low1056, multiplier: 2, motionEnabled: true))
        #expect(
            HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.qhd1440.size, low: low1080, multiplier: 2, motionEnabled: true))
        #expect(
            HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.hd1080.size, low: low1080, multiplier: 2, motionEnabled: true))

        // Excluded: fast720, 720p input, 3x/4x, window ME disabled, and non-16:9 aspect ratios.
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.qhd1440.size, low: low720, multiplier: 2, motionEnabled: true))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: low720, low: low720, multiplier: 2, motionEnabled: true))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.qhd1440.size, low: low1056, multiplier: 4, motionEnabled: true))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.hd1080.size, low: low1080, multiplier: 2, motionEnabled: false))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: VideoSize(width: 2560, height: 1600), low: VideoSize(width: 1822, height: 1138),
                multiplier: 2, motionEnabled: true))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: VideoSize(width: 2560, height: 1080), low: VideoSize(width: 1920, height: 810),
                multiplier: 2, motionEnabled: true))

        // ABBA switch OFF (`PLAYGLIDE_ADAPTIVE_SCALE_HD=0`) restores exact legacy 4K-only gating.
        #expect(
            HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.uhd4K.size, low: low1056, multiplier: 2, motionEnabled: true,
                hdEnabled: false))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.qhd1440.size, low: low1056, multiplier: 2, motionEnabled: true,
                hdEnabled: false))
        #expect(
            !HybridInterpolator.supportsAdaptiveFlowScale(
                input: InputPreset.hd1080.size, low: low1080, multiplier: 2, motionEnabled: true,
                hdEnabled: false))
    }

    @Test func anchorMapSupportsCeil16MacroblockGridsIncluding1080p() {
        let s1056 = HybridInterpolator.alignedHD1080Size
        let s1080 = InputPreset.hd1080.size
        let s720 = HybridInterpolator.adaptiveFlowScaleSize

        #expect(
            HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s1056, selectSize: s1056, motionGridSize: VideoSize(width: 120, height: 66)))
        #expect(
            HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s1080, selectSize: s1080, motionGridSize: VideoSize(width: 120, height: 68)))
        #expect(
            HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s720, selectSize: s720, motionGridSize: VideoSize(width: 80, height: 45)))

        // Rejects mismatched select low size or non-16x16 (e.g. 4x4) grids.
        #expect(
            !HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s720, selectSize: s1080, motionGridSize: VideoSize(width: 120, height: 68)))
        #expect(
            !HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s1056, selectSize: s1056, motionGridSize: VideoSize(width: 480, height: 264)))

        // ABBA switch OFF (`PLAYGLIDE_ADAPTIVE_SCALE_HD=0`) restores exact legacy `selectSize == motion * 16` gating.
        #expect(
            HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s1056, selectSize: s1056, motionGridSize: VideoSize(width: 120, height: 66),
                hdEnabled: false))
        #expect(
            !HybridInterpolator.supportsAnchorMap(
                activeSelectLow: s1080, selectSize: s1080, motionGridSize: VideoSize(width: 120, height: 68),
                hdEnabled: false))
    }

    @Test func spatialSymmetricSharpenSuppressesPreMetalFXCASOnlyWhenEnabled() {
        #expect(PreviewImageRenderer.effectiveHybridSharpenStrength(recipeSharpen: 0.10, suppressCAS: true) == 0)
        #expect(PreviewImageRenderer.effectiveHybridSharpenStrength(recipeSharpen: 0.14, suppressCAS: true) == 0)
        #expect(PreviewImageRenderer.effectiveHybridSharpenStrength(recipeSharpen: 0.10, suppressCAS: false) == 0.10)
        #expect(PreviewImageRenderer.effectiveHybridSharpenStrength(recipeSharpen: 0.0, suppressCAS: false) == 0)
    }

    @Test func chromaJBUIsDefaultOnWithOptOutSwitch() {
        if ProcessInfo.processInfo.environment["PLAYGLIDE_CHROMA_JBU"] != "0" {
            #expect(PreviewImageRenderer.chromaJBUEnabled)
        }
    }

    @Test func hybridShaderSpecAndComputeFastPathAreDefaultOnWithOptOutSwitches() {
        if ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_SHADER_SPEC"] != "0" {
            #expect(PreviewImageRenderer.hybridShaderSpecEnabled)
        } else {
            #expect(!PreviewImageRenderer.hybridShaderSpecEnabled)
        }
        if ProcessInfo.processInfo.environment["PLAYGLIDE_COMPUTE_FASTPATH"] != "0" {
            #expect(HybridInterpolator.computeFastPathEnabled)
        } else {
            #expect(!HybridInterpolator.computeFastPathEnabled)
        }
    }

    @Test func windowMotionEstimationInputSupportRespectsToggle() {
        let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let bgra = kCVPixelFormatType_32BGRA
        let yuy2 = kCVPixelFormatType_422YpCbCr8
        #expect(HybridInterpolator.supportsMotionEstimationInput(pixelFormat: nv12, windowMotionEnabled: false))
        #expect(HybridInterpolator.supportsMotionEstimationInput(pixelFormat: nv12, windowMotionEnabled: true))
        #expect(!HybridInterpolator.supportsMotionEstimationInput(pixelFormat: bgra, windowMotionEnabled: false))
        #expect(HybridInterpolator.supportsMotionEstimationInput(pixelFormat: bgra, windowMotionEnabled: true))
        #expect(!HybridInterpolator.supportsMotionEstimationInput(pixelFormat: yuy2, windowMotionEnabled: true))
    }

    @Test func highRefreshMotionDetailPoolCapacity() {
        // 2× always retains 3 slots; 3×/4× and 60→120 expand lazily only when enabled.
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 2, highRefreshPacing: false) == 3)
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 2, highRefreshPacing: true) == 3)
        #expect(
            HybridInterpolator.motionDetailPoolCapacity(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: true, highRefreshSizing: true) == 6)
        #expect(
            HybridInterpolator.motionDetailPoolCapacity(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: true, highRefreshSizing: false) == 3)
        #expect(
            HybridInterpolator.motionDetailPoolCapacity(
                multiplier: 2, highRefreshPacing: true, sixtyToOneTwenty: false, highRefreshSizing: true) == 3)
        #expect(
            HybridInterpolator.motionDetailPoolCapacity(
                multiplier: 2, highRefreshPacing: false, sixtyToOneTwenty: true, highRefreshSizing: true) == 3)
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 3, highRefreshPacing: false) == 3)
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 3, highRefreshPacing: true) == 6)
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 4, highRefreshPacing: false) == 3)
        #expect(HybridInterpolator.motionDetailPoolCapacity(multiplier: 4, highRefreshPacing: true) == 8)
    }

    @Test func tripleExactPhaseGatingAndDyadicQuantization() {
        // Apple VT dyadic eighth quantization matches empirically measured hardware output phases.
        #expect(HybridInterpolator.vtActualLowLatencyPhase(for: 0.5) == 0.5)
        #expect(HybridInterpolator.vtActualLowLatencyPhase(for: 0.25) == 0.25)
        #expect(HybridInterpolator.vtActualLowLatencyPhase(for: 0.75) == 0.75)
        #expect(HybridInterpolator.vtActualLowLatencyPhase(for: 1.0 / 3.0) == 0.375)
        #expect(HybridInterpolator.vtActualLowLatencyPhase(for: 2.0 / 3.0) == 0.625)

        // Exact-phase correction activates strictly for non-dyadic 3× phases when enabled, never for 2× or 4×.
        #expect(!HybridInterpolator.needsExactPhaseCorrection(phase: 0.5, enabled: true))
        #expect(!HybridInterpolator.needsExactPhaseCorrection(phase: 0.25, enabled: true))
        #expect(!HybridInterpolator.needsExactPhaseCorrection(phase: 0.75, enabled: true))
        #expect(HybridInterpolator.needsExactPhaseCorrection(phase: 1.0 / 3.0, enabled: true))
        #expect(HybridInterpolator.needsExactPhaseCorrection(phase: 2.0 / 3.0, enabled: true))
        #expect(!HybridInterpolator.needsExactPhaseCorrection(phase: 1.0 / 3.0, enabled: false))
        #expect(!HybridInterpolator.needsExactPhaseCorrection(phase: 2.0 / 3.0, enabled: false))
    }

    @Test func phase9And10FeatureSwitchesAndForwardMotionSizeAreOrthogonal() {
        let low1056 = HybridInterpolator.alignedHD1080Size
        let half1056 = VideoSize(width: 960, height: 528)
        let low1080 = InputPreset.hd1080.size
        let half1080 = VideoSize(width: 960, height: 540)
        let low720 = HybridInterpolator.adaptiveFlowScaleSize
        let half720 = VideoSize(width: 640, height: 360)

        // Default OFF restores v1.6.8 half-resolution forward ME; ON enables full-resolution C8.
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low1056, fullResolution: false) == half1056)
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low1056, fullResolution: true) == low1056)
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low1080, fullResolution: false) == half1080)
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low1080, fullResolution: true) == low1080)
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low720, fullResolution: false) == half720)
        #expect(HybridInterpolator.resolvedForwardMotionSize(for: low720, fullResolution: true) == low720)

        // Verify reserved selectMotion and compose/quality bits do not overlap existing bits (0..1, 3, 6, 13, 15, 16, 17).
        let existingSelectMask = (1 << 0) | (1 << 1) | (1 << 15) | (1 << 17)
        let s1 = HybridInterpolator.selectMotionFeatureFlags(
            lowStaticPanGuard: true, fastPanRescue96: false, inlineAnchorChroma: false)
        let s2 = HybridInterpolator.selectMotionFeatureFlags(
            lowStaticPanGuard: false, fastPanRescue96: true, inlineAnchorChroma: false)
        let s3 = HybridInterpolator.selectMotionFeatureFlags(
            lowStaticPanGuard: false, fastPanRescue96: false, inlineAnchorChroma: true)
        #expect(s1 != 0 && s2 != 0 && s3 != 0)
        #expect((s1 & s2) == 0 && (s1 & s3) == 0 && (s2 & s3) == 0)
        #expect(((s1 | s2 | s3) & existingSelectMask) == 0)

        let existingComposeMask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 6) | (1 << 13) | (1 << 16) | (1 << 17)
        let c1 = HybridInterpolator.composeFeatureFlags(singleSideDetailDamp: true, unverifiedCASDamp: false)
        let c2 = HybridInterpolator.composeFeatureFlags(singleSideDetailDamp: false, unverifiedCASDamp: true)
        #expect(c1 != 0 && c2 != 0)
        #expect((c1 & c2) == 0)
        #expect(((c1 | c2) & existingComposeMask) == 0)

        // Defaults match v1.6.8 crisp baseline (#1..5 OFF, #6 inlineAnchorChroma ON).
        #expect(!HybridInterpolator.lowStaticPanGuardEnabled)
        #expect(!HybridInterpolator.fastPanRescue96Enabled)
        #expect(HybridInterpolator.inlineAnchorChromaEnabled)
        #expect(!HybridInterpolator.singleSideDetailDampEnabled)
        #expect(!HybridInterpolator.unverifiedCASDampEnabled)
        #expect(!HybridInterpolator.fullResForwardMotionEnabled)
    }

    @Test func identityLowFixAndBGRAHybridParitySwitchesAreDefaultOnAndOrthogonal() {
        if ProcessInfo.processInfo.environment["PLAYGLIDE_IDENTITY_LOW_FIX"] != "0" {
            #expect(HybridInterpolator.identityLowFixEnabled)
        } else {
            #expect(!HybridInterpolator.identityLowFixEnabled)
        }
        if ProcessInfo.processInfo.environment["PLAYGLIDE_BGRA_HYBRID_PARITY"] != "0" {
            #expect(PreviewImageRenderer.bgraHybridParityEnabled)
        } else {
            #expect(!PreviewImageRenderer.bgraHybridParityEnabled)
        }
        let existingComposeMask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 6) | (1 << 13) | (1 << 16) | (1 << 17)
        let dampMask = HybridInterpolator.composeFeatureFlags(
            singleSideDetailDamp: true, unverifiedCASDamp: true, identityLowFix: false)
        let fixMask = HybridInterpolator.composeFeatureFlags(
            singleSideDetailDamp: false, unverifiedCASDamp: false, identityLowFix: true)
        #expect(fixMask == 1_048_576)
        #expect((fixMask & existingComposeMask) == 0)
        #expect((fixMask & dampMask) == 0)
    }
}
