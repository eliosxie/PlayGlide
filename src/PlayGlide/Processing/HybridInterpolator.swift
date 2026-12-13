import CoreMedia
import CoreVideo
import Foundation
import Metal
import Synchronization
import VideoToolbox

/// Automatic 1440p/4K 2× path (`PLAYGLIDE_HYBRID_VT=0` disables): originals keep their native size; each midpoint comes from VT
/// low-latency interpolation of downscaled copies, upscaled with Catmull-Rom, and pixels that are
/// unchanged between the sources take the source value so static detail stays native and does not flicker.
/// Confined to FrameProcessor's actor; the native VT call is awaited by the actor itself.
final class HybridInterpolator {
    /// Controls moving-region 4K/1440p high-frequency detail recovery and overshoot-clamped CAS sharpening.
    /// Default `.detail` runs 16×16 media-engine motion estimation in parallel with VT 1080p and applies light
    /// CAS (`0.10`) on moving pixels; `PLAYGLIDE_HYBRID_DETAIL=none` disables both for A/B runs.
    enum DetailMode: String, Sendable {
        case none
        case cas
        case detail
        case detailOnly = "detail-only"

        static let configured =
            Self(rawValue: ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_DETAIL"] ?? "") ?? .detail
        private static let configuredSharpen: Float? = {
            guard let raw = Float(ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_SHARPEN"] ?? ""),
                raw.isFinite
            else { return nil }
            return min(max(raw, 0), 0.25)
        }()

        var usesMotion: Bool { self == .detail || self == .detailOnly }
        var sharpenStrength: Float {
            switch self {
            case .cas:
                return Self.configuredSharpen ?? 0.14
            case .detail:
                return Self.configuredSharpen ?? 0.10
            case .none, .detailOnly:
                return 0
            }
        }
    }

    /// Media-engine motion estimation timestamps for separating overlapping ME work from VT wait time.
    struct MotionTiming: Sendable, Equatable {
        let startedAt: Double
        let backwardFinishedAt: Double
        let forwardFinishedAt: Double?
    }

    /// Hardware motion vectors estimated concurrently with VT on the media engine.
    /// `backward` maps `B → A` (always computed in detail mode); `forward` maps `A → B` when bidirectional
    /// occlusion estimation is enabled (`PLAYGLIDE_HYBRID_BIDIR != "0"`).
    struct MotionFields: Sendable {
        let backward: CVReadOnlyPixelBuffer
        let forward: CVReadOnlyPixelBuffer?
        let timing: MotionTiming?

        init(
            backward: CVReadOnlyPixelBuffer,
            forward: CVReadOnlyPixelBuffer?,
            timing: MotionTiming? = nil
        ) {
            self.backward = backward
            self.forward = forward
            self.timing = timing
        }
    }

    /// Progressive thread-safe handle for concurrent media-engine motion estimation (`B → A` then `A → B`).
    /// Exposes `.value` for full completion and `wait(budget:)` for bounded presentation-deadline waiting
    /// that gracefully degrades to an already-ready backward field or pure VT midpoint (`nil`) on timeout.
    final class MotionEstimationHandle: Sendable {
        private struct State: Sendable {
            var startedAt: Double?
            var backward: CVReadOnlyPixelBuffer?
            var backwardFinishedAt: Double?
            var forward: CVReadOnlyPixelBuffer?
            var forwardFinishedAt: Double?
            var finished = false
            typealias Waiter = (
                continuation: CheckedContinuation<MotionFields?, Never>, timeout: Task<Void, Never>?
            )
            var waiters: [UUID: Waiter] = [:]

            var currentBest: MotionFields? {
                guard let backward else { return nil }
                let timing = startedAt.flatMap { start in
                    backwardFinishedAt.map { backwardEnd in
                        MotionTiming(
                            startedAt: start, backwardFinishedAt: backwardEnd,
                            forwardFinishedAt: forwardFinishedAt)
                    }
                }
                return MotionFields(backward: backward, forward: forward, timing: timing)
            }
        }

        let sessionEpoch: UInt64
        let pairID: UInt64
        private let state = Mutex(State())
        private let taskBox = Mutex<Task<MotionFields?, Never>?>(nil)

        init(
            sessionEpoch: UInt64 = 0,
            pairID: UInt64 = 0,
            operation: @escaping @Sendable (MotionEstimationHandle) async -> Void
        ) {
            self.sessionEpoch = sessionEpoch
            self.pairID = pairID
            let task = Task { () -> MotionFields? in
                await operation(self)
                return self.markFinished()
            }
            taskBox.withLock { $0 = task }
        }

        func recordBackward(_ buffer: CVReadOnlyPixelBuffer, startedAt: Double, finishedAt: Double) {
            state.withLock {
                $0.startedAt = startedAt
                $0.backward = buffer
                $0.backwardFinishedAt = finishedAt
            }
        }

        func recordForward(_ buffer: CVReadOnlyPixelBuffer, finishedAt: Double) {
            state.withLock {
                $0.forward = buffer
                $0.forwardFinishedAt = finishedAt
            }
        }

        @discardableResult
        func markFinished() -> MotionFields? {
            let (result, waiters) = state.withLock {
                state -> (
                    MotionFields?,
                    [(continuation: CheckedContinuation<MotionFields?, Never>, timeout: Task<Void, Never>?)]
                ) in
                state.finished = true
                let result = state.currentBest
                let waiters = Array(state.waiters.values)
                state.waiters.removeAll(keepingCapacity: false)
                return (result, waiters)
            }
            taskBox.withLock { $0 = nil }
            for waiter in waiters {
                waiter.timeout?.cancel()
                waiter.continuation.resume(returning: result)
            }
            return result
        }

        var isFinished: Bool { state.withLock(\.finished) }
        var currentBest: MotionFields? { state.withLock(\.currentBest) }

        var value: MotionFields? {
            get async {
                let task = taskBox.withLock { $0 }
                if let task { return await task.value }
                return currentBest
            }
        }

        /// Waits up to `budget` seconds for full motion estimation to finish; if the deadline expires first,
        /// immediately returns the best available partial field (`backward`-only or `nil`) without blocking.
        func wait(budget seconds: Double) async -> MotionFields? {
            let immediate: (done: Bool, best: MotionFields?) = state.withLock { ($0.finished, $0.currentBest) }
            if immediate.done || !seconds.isFinite || seconds <= 0 {
                return immediate.best
            }
            let waiterID = UUID()
            let timeoutNanos = UInt64(min(seconds, 1.0) * 1_000_000_000)
            return await withCheckedContinuation { continuation in
                let registered = state.withLock { state -> (finished: Bool, best: MotionFields?) in
                    if state.finished { return (true, state.currentBest) }
                    state.waiters[waiterID] = (continuation, nil)
                    return (false, nil)
                }
                if registered.finished {
                    continuation.resume(returning: registered.best)
                    return
                }
                let timeoutTask = Task { [self] in
                    try? await Task.sleep(nanoseconds: timeoutNanos)
                    guard !Task.isCancelled else { return }
                    let timedOut = self.state.withLock {
                        state -> (CheckedContinuation<MotionFields?, Never>, MotionFields?)? in
                        guard let pending = state.waiters.removeValue(forKey: waiterID) else { return nil }
                        return (pending.continuation, state.currentBest)
                    }
                    if let (pending, best) = timedOut {
                        pending.resume(returning: best)
                    }
                }
                let alreadyFinished = state.withLock { state -> Bool in
                    guard var entry = state.waiters[waiterID] else { return true }
                    entry.timeout = timeoutTask
                    state.waiters[waiterID] = entry
                    return false
                }
                if alreadyFinished {
                    timeoutTask.cancel()
                }
            }
        }
    }

    private struct SelectMotionSpecKey: Hashable, Sendable {
        let hasForwardMotion: Bool
        let sampleMid: Bool
        let useAnchorMap: Bool
        let restoresStatic: Bool
        let motionFlags: UInt32
    }

    private final class SelectMotionPipelineCache: Sendable {
        private let entries: Mutex<[SelectMotionSpecKey: any MTLComputePipelineState]>
        init(_ initial: [SelectMotionSpecKey: any MTLComputePipelineState] = [:]) {
            entries = Mutex(initial)
        }
        func lookup(_ key: SelectMotionSpecKey) -> (any MTLComputePipelineState)? {
            entries.withLock { $0[key] }
        }
        func insert(_ key: SelectMotionSpecKey, value: any MTLComputePipelineState) {
            entries.withLock { $0[key] = value }
        }
    }

    private struct HybridPipelines: Sendable {
        let loadedFromPrecompiledMetallib: Bool
        let library: any MTLLibrary
        let shrinkLuma: any MTLComputePipelineState
        let shrinkChroma: any MTLComputePipelineState
        let buildStaticAnchorMapLuma: any MTLComputePipelineState
        let buildStaticAnchorMapChroma: any MTLComputePipelineState
        let updateHUDPersistMap: any MTLComputePipelineState
        let poolPersistOpaque4x: any MTLComputePipelineState
        let poolOpqZoneRaw4x: any MTLComputePipelineState
        let poolGradZoneSparseTG4x: any MTLComputePipelineState
        let gateOpqSeedsTG: any MTLComputePipelineState
        let dilateMask2DTG: any MTLComputePipelineState
        let dilateMask2DSparseTG: any MTLComputePipelineState
        let dilateGradH1D: any MTLComputePipelineState
        let gateOpqSeedsByGradV: any MTLComputePipelineState
        let dilateMask1D: any MTLComputePipelineState
        let buildHUDInpaintMask: any MTLComputePipelineState
        let seedHUDInpaintL1: any MTLComputePipelineState
        let pullPushDownPair: any MTLComputePipelineState
        let pullPushUpPair: any MTLComputePipelineState
        let finalizeHUDInpaintPair: any MTLComputePipelineState
        let stampPorterDuffAnchor: any MTLComputePipelineState
        let selectMotion: any MTLComputePipelineState
        let selectMotionBidir: any MTLComputePipelineState
        let selectMotionSampleMid: any MTLComputePipelineState
        let selectMotionBidirSampleMid: any MTLComputePipelineState
        let specializedSelectMotion: SelectMotionPipelineCache
        let mergeNV12: any MTLComputePipelineState
        let mergeBGRA: any MTLComputePipelineState
        let mergeDetailNV12: any MTLComputePipelineState
        let mergeDetailBGRA: any MTLComputePipelineState
        let mergeNV12Out: any MTLComputePipelineState
        let mergeDetailNV12Out: any MTLComputePipelineState
        let mergeNV12Out2x: any MTLComputePipelineState
        let mergeDetailNV12Out2x: any MTLComputePipelineState
    }

    private static let pipelineCache = Mutex<[UInt64: HybridPipelines]>([:])

    /// Chromatic bilateral rescue for adaptive 720p midpoints with large-surface, brightening-only, and
    /// static-HUD guards (`PLAYGLIDE_CHROMATIC_RESCUE=0` opts out for A/B rollback).
    static let chromaticRescueEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_CHROMATIC_RESCUE"] != "0"

    static let lazyResourcesEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_LAZY_RESOURCES"] != "0"
    /// Contrast-gated background motion borrowing around static high-contrast HUD text
    /// (`PLAYGLIDE_HYBRID_HUD_DEHALO=0` opts out for A/B rollback).
    static let hudDehaloEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_HUD_DEHALO"] != "0"
    /// Fuse hybrid midpoint composition directly into the 10-bit `MTLFXSpatialScaler` input texture on one
    /// `MTLCommandBuffer` (`PLAYGLIDE_SPATIAL_DEFERRED_COMPOSE=0` restores eager 420v round-trip for A/B rollback).
    static let spatialDeferredComposeEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SPATIAL_DEFERRED_COMPOSE"] != "0"
    /// Fallback to the ready VT midpoint instead of holding the previous original frame if deferred hybrid
    /// texture mapping fails (`PLAYGLIDE_DEFERRED_FALLBACK_MIDPOINT=0` restores previous-frame placeholder).
    static let deferredFallbackMidpointEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_DEFERRED_FALLBACK_MIDPOINT"] != "0"
    /// Use IEEE-754 exponent bit-mask checks for motion vectors so Metal's default fast-math mode cannot
    /// optimize `isfinite()` away (`PLAYGLIDE_SHADER_SAFE_FINITE=0` restores legacy `isfinite` for A/B).
    static let shaderSafeFiniteEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SHADER_SAFE_FINITE"] != "0"
    /// Precompute hybrid `selectMotion` asynchronously into a bounded 3-slot Metal texture pool synced via
    /// `MTLSharedEvent` so the display link callback skips compute work (`PLAYGLIDE_PRECOMPUTE_MOTION_DETAIL=0`
    /// opts out for A/B rollback).
    static let precomputeMotionDetailEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PRECOMPUTE_MOTION_DETAIL"] != "0"
    /// Fuse CPU 2:1 NV12 luma and chroma downscale into a single parallel barrier and move 540p forward
    /// downscaling into the concurrent motion-estimation task (`PLAYGLIDE_FUSED_CPU_SHRINK=1`).
    static let fusedCPUShrinkEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_FUSED_CPU_SHRINK"] == "1"
    /// Preserve paired moving-detail sharpness on MetalFX Spatial 4K paths without disturbing static HUD
    /// (`PLAYGLIDE_SPATIAL_MOVING_DETAIL=0` opts out for A/B rollback).
    static let spatialMovingDetailEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SPATIAL_MOVING_DETAIL"] != "0"
    /// Protect fast-moving small icons crossing smooth static backgrounds via local 3×3 envelope
    /// breakout gating without degrading high-contrast static text (`PLAYGLIDE_HYBRID_ICON_ENVELOPE=0` opts out).
    static let iconEnvelopeEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_ICON_ENVELOPE"] != "0"
    /// Modulate midpoint CAS inversely with motion-detail confidence `(1 - 0.65 * conf)` so occlusion fallback
    /// regions match native 4K sharpness without over-sharpening recovered moving detail (`PLAYGLIDE_ADAPTIVE_CAS=0`
    /// opts out for A/B rollback).
    static let adaptiveCASEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ADAPTIVE_CAS"] != "0"
    /// Unconditionally enforce forward-backward cycle consistency (including bilateral collapse on symmetric-error
    /// periodic textures such as fences and grass; `PLAYGLIDE_STRICT_FB_CONSISTENCY=0` opts out for A/B rollback).
    static let strictFBConsistencyEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_STRICT_FB_CONSISTENCY"] != "0"
    /// Cap post-VT wait on concurrent media-engine motion estimation to the remaining midpoint scheduling budget
    /// (`PLAYGLIDE_BOUNDED_ME_WAIT=0` opts out for A/B rollback; falls back to ready backward ME or pure VT).
    static let boundedMotionWaitEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_BOUNDED_ME_WAIT"] != "0"
    /// Align 4:2:0 chroma siting and skip redundant 1:1 luma/chroma difference taps when `low == input`
    /// (`PLAYGLIDE_IDENTITY_HYBRID_SITING_FIX=0` opts out for A/B rollback).
    static let identityHybridSitingFixEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_IDENTITY_HYBRID_SITING_FIX"] != "0"
    /// Align VideoToolbox motion-vector UV lookups to padded macroblock dimensions (`ceil(H/blockPx) * blockPx`)
    /// so non-16-aligned heights like 1080p (`120×68`) and 540p (`60×34`) map without vertical drift
    /// (`PLAYGLIDE_MV_GRID_ALIGN=0` restores legacy unscaled UV lookup for A/B rollback).
    static let mvGridAlignEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_MV_GRID_ALIGN"] != "0"
    /// Zero out-of-bounds motion-warped UV samples and clamp CAS/RCAS taps to the active source rect
    /// (`PLAYGLIDE_MOTION_OOB_GUARD=0` opts out for A/B rollback).
    static let motionOOBGuardEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_MOTION_OOB_GUARD"] != "0"
    /// Enable Metal `.gather()` anti-ringing/bilateral chroma fetches, safe `identityLow` dead-code elimination,
    /// and 1:1 `previewCatmullRom` bypass (`PLAYGLIDE_SHADER_GATHER_OPT=0` opts out for A/B rollback).
    static let shaderGatherOptEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SHADER_GATHER_OPT"] != "0"
    /// Use `MTLDispatchType.concurrent` compute encoders for disjoint luma/chroma or pair downscales
    /// (`PLAYGLIDE_CONCURRENT_SHRINK_ENCODER=0` restores serial compute encoding for A/B rollback).
    static let concurrentShrinkEncoderEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_CONCURRENT_SHRINK_ENCODER"] != "0"
    /// Pass `.currentBufferWillBeNextReferenceBuffer` on every sequential frame pair per SDK semantics so VT
    /// caches the current buffer's pyramid from pair 1 onward (`PLAYGLIDE_ME_NEXT_REF_HINT=0` restores legacy gating).
    static let meNextRefHintEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ME_NEXT_REF_HINT"] != "0"
    /// Motion- and static-contrast-gated cleanup of false `lowStatic`/`staticW`/`strokeW` zero-crossing contours
    /// on smooth moving surfaces, opaque HUD bar hole prevention, and occlusion-aware HUD edge deghosting
    /// (`PLAYGLIDE_STATIC_CONTOUR_GUARD=0` opts out for A/B rollback).
    static let staticContourGuardEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_STATIC_CONTOUR_GUARD"] != "0"
    /// Suppress occlusion-halo CAS/RCAS amplification, grazing silhouette rim speckles in `strokeW`, and
    /// unverified one-sided chroma/luma detail artifacts (`PLAYGLIDE_HALO_SUPPRESS=0` opts out for A/B rollback).
    static let haloSuppressEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HALO_SUPPRESS"] != "0"
    /// Seamlessly shift 4K `hd1080` VT interpolation from 1080p to 720p Flow Scale during fast camera pans
    /// (keeping 100% interpolated cadence, 1080p motion estimation, and 4K HUD/detail recovery;
    /// `PLAYGLIDE_ADAPTIVE_FLOW_SCALE=0` opts out for A/B rollback).
    static let adaptiveFlowScaleEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ADAPTIVE_FLOW_SCALE"] != "0"
    static let adaptiveFlowScaleSize = VideoSize(width: 1280, height: 720)
    /// Zero-lag `3×2` tiled 2D phase-correlation fast-pan pre-switch (Kuglin & Hines 1975; Foroosh et al.
    /// IEEE TPAMI 2002; Bolme et al. CVPR 2010 PSR; Fischler & Bolles CACM 1981 consensus): detects coherent
    /// fast pans on the current `(previous, current)` low-res luma pair in ~0.09 ms CPU via `vDSP` 2D FFT
    /// so onset frames enter 720p Flow Scale immediately without 1-frame lag (`PLAYGLIDE_ADAPTIVE_FLOW_PRESWITCH=0`
    /// opts out for A/B rollback).
    static let adaptiveFlowScalePreSwitchEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ADAPTIVE_FLOW_PRESWITCH"] != "0"
    /// Rescues bounded small-to-medium moving structures (rotating minimap icons, 3rd-person character faces)
    /// blurred by 720p VT using diamond-refined bilateral 1080p matching and native 4K synthesis
    /// (`PLAYGLIDE_BILATERAL_FLOW_RESCUE=0` opts out for A/B rollback).
    static let bilateralFlowRescueEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_BILATERAL_FLOW_RESCUE"] != "0"
    /// Neutralizes Apple VTLowLatencyFrameInterpolation's vertical clamp-to-zero padding along top/bottom
    /// border rows on non-16-aligned 420v heights (e.g. 1920x1080) where Cb/Cr->0 produces green edges
    /// (`PLAYGLIDE_VT_BORDER_GUARD=0` opts out for A/B rollback). Serves as defense-in-depth for macOS 26,
    /// native 1080p capture, and any fallback away from 32-aligned 1920x1056.
    static let vtBorderGuardEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_VT_BORDER_GUARD"] != "0"
    /// On macOS 27+, align non-identity 1920x1080 VT interpolation buffers down to 32-aligned 1920x1056
    /// (`1920 % 32 == 0, 1056 % 32 == 0`) to eliminate Apple VT's 1080p vertical zero-padding green edge
    /// at the source (`badPx = 0`, ~1.5 ms faster on ANE, persisted in App Sandbox ANE cache at ~105 ms).
    /// Never applied on macOS 26 (requires exact 16:9) or identity 1080p capture (`PLAYGLIDE_VT_ALIGN_1056=0` opts out).
    static let vtAligned1080Enabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_VT_ALIGN_1056"] != "0"
    static let alignedHD1080Size = VideoSize(width: 1920, height: 1056)
    /// Fuse 32BGRA hybrid composition (used by ScreenCaptureKit window capture) directly
    /// into the Metal preview render pass, avoiding full-frame 32BGRA intermediate write/readback and
    /// synchronous `waitUntilCompleted()` (`PLAYGLIDE_DEFERRED_BGRA=0` opts out for A/B rollback).
    static let deferredBGRAComposeEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_DEFERRED_BGRA"] != "0"
    /// Two-level (`1056p -> 4K`) Tikhonov-damped Symmetric Bilateral Lucas-Kanade sub-pixel MV refinement
    /// with iso-luminant chroma guard (Bouguet 2001 §2.2-2.3 / Baker & Matthews IJCV 2004 / Park et al. ECCV 2020 BMBC;
    /// `PLAYGLIDE_SUBPIXEL_MV_REFINE=0` opts out for A/B rollback).
    static let subpixelMVRefineEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SUBPIXEL_MV_REFINE"] != "0"
    /// Scale-consistent (`1056p` vs `1056p`) VT sharpness-collapse & fast-icon bilateral rescue on `hd1080`
    /// (Burt & Adelson IEEE TCOM 1983 / Park et al. ECCV 2020 BMBC; `PLAYGLIDE_HD1080_SHARPNESS_RESCUE=0` opts out).
    static let hd1080SharpnessRescueEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HD1080_SHARPNESS_RESCUE"] != "0"
    /// Static-HUD outlined-digit disocclusion (Porter-Duff SIGGRAPH 1984 convex-combination guard) & Karis/Salvi
    /// non-static temporal-spatial envelope dehalo (Karis SIGGRAPH 2014 / Salvi GDC 2016; `PLAYGLIDE_HUD_DEHALO_V2=0` opts out).
    static let hudDehaloV2Enabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HUD_DEHALO_V2"] != "0"
    /// Extend static HUD contrast anchors and 4K local static contrast with ITU-R BT.2100-2 Table 6 NCL chroma
    /// contrast (`1.4746 * max(|dCb|, |dCr|)`) on temporally chroma-stationary pixels so saturated low-luma HUD
    /// icons (dark red/blue/purple/green stars and bars over dark outlines) stay locked during fast pans
    /// (`PLAYGLIDE_CHROMA_STATIC_ANCHOR=0` restores legacy luma-only anchors for A/B rollback).
    static let chromaStaticAnchorEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_CHROMA_STATIC_ANCHOR"] != "0"
    /// Specialize `selectMotion` via `MTLFunctionConstantValues` + `buildStaticAnchorMap` prepass on exact 16×16
    /// macroblock grids (`1920×1056`), cutting `selectMotion` GPU time ~41% bit-exact
    /// (`PLAYGLIDE_SPECIALIZED_SELECT_MOTION=0` restores legacy unspecialized single-pass `selectMotion`).
    static let specializedSelectMotionEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SPECIALIZED_SELECT_MOTION"] != "0"
    /// Pre-VT temporal-persistent static HUD separation & Pull-Push pyramid inpainting (Burt & Adelson 1983 /
    /// Kraus & Strengert 2007) on `720p` fast-pan Adaptive Flow Scale pairs so Apple VT interpolates unobstructed
    /// world motion behind fixed HUD text/icons before native 4K HUD compositing
    /// (`PLAYGLIDE_PRE_VT_HUD_INPAINT=0` opts out for A/B rollback).
    static let preVTHUDInpaintEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PRE_VT_HUD_INPAINT"] != "0"
    /// Batches dependent Pre-VT GPU downscale (`lowFrame` / `fastLowFrame`) and Pull-Push HUD inpainting
    /// (`inpaintLowPair`) into a single serial `MTLCommandBuffer` + `waitUntilCompleted()` on paths without
    /// intervening CPU readbacks (`PLAYGLIDE_PREVT_BATCH_CMD=0` opts out for A/B rollback).
    static let preVTBatchCommandEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PREVT_BATCH_CMD"] != "0"
    var preVTBatchCommandOverride: Bool?
    var isPreVTBatchCommandEnabled: Bool { preVTBatchCommandOverride ?? Self.preVTBatchCommandEnabled }
    /// Replaces the 8-pass Pre-VT HUD zone/mask front-end (`poolPersistOpaque4x` + separable dilations)
    /// with a bit-exact 6-pass threadgroup-fused sparse front-end (`poolOpqZoneRaw4x` + `poolGradZoneSparseTG4x`
    /// + `gateOpqSeedsTG` + `dilateMask2DTG` + `dilateMask2DSparseTG`), skipping ~93% of non-HUD tiles
    /// (`PLAYGLIDE_PREVT_SPARSE_GRAD=0` opts out for A/B rollback).
    static let preVTSparseGradEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PREVT_SPARSE_GRAD"] != "0"
    var preVTSparseGradOverride: Bool?
    var isPreVTSparseGradEnabled: Bool { preVTSparseGradOverride ?? Self.preVTSparseGradEnabled }

    let input: VideoSize
    let low: VideoSize
    let multiplier: Int
    let detailMode: DetailMode
    let reusedCompiledPipelines: Bool
    var loadedFromPrecompiledMetallib: Bool { pipelines.loadedFromPrecompiledMetallib }
    var hasMotionEstimation: Bool { motionSession != nil }
    var supportsAdaptiveFlowScale: Bool {
        fastSession != nil && fastSourcePool != nil && fastDestinationPool != nil
    }
    var adaptiveFastSession: VTFrameProcessor? { fastSession }
    let session = VTFrameProcessor()
    private let fastSession: VTFrameProcessor?
    private let fastSourcePool: PixelBufferPool?
    private let fastCleanSourcePool: PixelBufferPool?
    private var lowCleanSourcePool: PixelBufferPool?
    private let fastDestinationPool: PixelBufferPool?
    private let motionSession: VTMotionEstimationSession?
    private let forwardMotionSession: VTMotionEstimationSession?
    let motionSize: VideoSize
    private let forwardMotionSize: VideoSize
    private let selectSize: VideoSize
    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let pipelines: HybridPipelines
    private var shrinkLuma: any MTLComputePipelineState { pipelines.shrinkLuma }
    private var shrinkChroma: any MTLComputePipelineState { pipelines.shrinkChroma }
    private var selectMotion: any MTLComputePipelineState { pipelines.selectMotion }
    private var selectMotionBidir: any MTLComputePipelineState { pipelines.selectMotionBidir }
    private var selectMotionSampleMid: any MTLComputePipelineState { pipelines.selectMotionSampleMid }
    private var selectMotionBidirSampleMid: any MTLComputePipelineState { pipelines.selectMotionBidirSampleMid }
    private var mergeNV12: any MTLComputePipelineState { pipelines.mergeNV12 }
    private var mergeBGRA: any MTLComputePipelineState { pipelines.mergeBGRA }
    private var mergeDetailNV12: any MTLComputePipelineState { pipelines.mergeDetailNV12 }
    private var mergeDetailBGRA: any MTLComputePipelineState { pipelines.mergeDetailBGRA }
    private var mergeNV12Out: any MTLComputePipelineState { pipelines.mergeNV12Out }
    private var mergeDetailNV12Out: any MTLComputePipelineState { pipelines.mergeDetailNV12Out }
    private var mergeNV12Out2x: any MTLComputePipelineState { pipelines.mergeNV12Out2x }
    private var mergeDetailNV12Out2x: any MTLComputePipelineState { pipelines.mergeDetailNV12Out2x }
    private struct HUDInpaintPyramid {
        let size: VideoSize
        let opqZoneRaw: any MTLTexture
        let opqZoneSeed: any MTLTexture
        let opqZoneHoriz: any MTLTexture
        let opqZoneFinal: any MTLTexture
        let gradZoneRaw: any MTLTexture
        let gradZoneHoriz: any MTLTexture
        let maskRaw: any MTLTexture
        let maskH: any MTLTexture
        let maskDil: any MTLTexture
        let pyrA: [any MTLTexture]
        let pyrB: [any MTLTexture]
        let pushA: [any MTLTexture]
        let pushB: [any MTLTexture]
    }
    private struct ActivePreVTCleanPair {
        let pairIDs: (ObjectIdentifier, ObjectIdentifier)
        let previous: CVReadOnlyPixelBuffer
        let current: CVReadOnlyPixelBuffer
        let dilatedMask: any MTLTexture
        let size: VideoSize
    }
    private var motionDetailTexture: (any MTLTexture)?
    private var motionAnchorTexture: (any MTLTexture)?
    private var motionAnchorScratchTexture: (any MTLTexture)?
    private var hudPersistTextures: [any MTLTexture] = []
    private var hudPersistReadIndex = 0
    private var hudPersistNeedsClear = true
    private var hudPersistMovingFrames = 0
    private var lastSceneMoving = false
    private var lastPanMoving = false
    private var lastPanCalmPairs = 0
    var shouldInpaintBaseLowForPan: Bool { lastPanMoving }
    private var lastHUDPersistPairIDs: (ObjectIdentifier, ObjectIdentifier)?
    static let hudPersistMinAge: UInt32 = 8
    private var hudInpaintPyramids: [VideoSize: HUDInpaintPyramid] = [:]
    private var lastPreVTCleanPair: ActivePreVTCleanPair?
    private var motionDetailPool: MotionDetailSlotPool?
    var precomputedMotionPoolExhaustions: Int { motionDetailPool?.exhaustionFallbacks ?? 0 }
    var precomputedMotionInUseCount: Int { motionDetailPool?.inUseCount ?? 0 }
    private let cache: CVMetalTextureCache
    private var textureCacheFlushCounter = 0
    private let transfer: VTPixelTransferSession
    private let sourceFormat: OSType
    private let sourceRequirements: [String: any Sendable]
    private var sourcePool: PixelBufferPool?
    var hasAllocatedSourcePool: Bool { sourcePool != nil }
    private let requiredSourceRowAlignment: Int
    private let motionSourcePool: PixelBufferPool?
    private let forwardSourcePool: PixelBufferPool?
    private let destinationPool: PixelBufferPool
    private var outputPool: PixelBufferPool?
    private var outputNV12Pool: PixelBufferPool?
    var hasAllocatedOutputPools: Bool { outputPool != nil || outputNV12Pool != nil }
    private(set) var lastPrecomputedHDRModeBits: Int = 0
    private let outputsNV12 = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_NV12_OUT"] != "0"
    private final class ForwardLowCache: Sendable {
        private let entries = Mutex<[(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)]>([])
        func lookup(_ key: CVReadOnlyPixelBuffer) -> CVReadOnlyPixelBuffer? {
            entries.withLock { $0.first(where: { $0.source === key })?.low }
        }
        func insert(key: CVReadOnlyPixelBuffer, value: CVReadOnlyPixelBuffer) {
            entries.withLock { list in
                list = Array((list + [(key, value)]).suffix(2))
            }
        }
        func removeAll() { entries.withLock { $0.removeAll() } }
    }

    private final class EpochCounter: Sendable {
        private let value = Atomic<UInt64>(0)
        func current() -> UInt64 { value.load(ordering: .acquiring) }
        func advance() { value.wrappingAdd(1, ordering: .releasing) }
    }

    private var cachedLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    private var cachedFastLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    private var cachedMotionLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    private var pendingLowCacheHits = 0
    private var pendingLowCacheMisses = 0
    private var pendingLowGPUWait: Double = 0
    private var pendingLowGPUExecution: Double = 0
    private var pendingLowCPUDuration: Double = 0
    private var pendingFastLowGPUWait: Double = 0
    private var pendingFastLowGPUExecution: Double = 0
    private var pendingInpaintGPUWait: Double = 0
    private var pendingInpaintGPUExecution: Double = 0
    private var pendingForwardShrinkCPU: Double = 0
    private let cachedForwardLow = ForwardLowCache()
    private var lastMotionCurrentBufferID: ObjectIdentifier?
    private(set) var lastMotionUsedReferenceHint = false
    private let motionEpochBox = EpochCounter()
    private let sessionsEnded = Atomic<Bool>(false)
    private var motionPairCounter: UInt64 = 0
    private var activeMotionHandle: MotionEstimationHandle?
    /// Fuses hybrid midpoint composition directly into the Metal preview render pass, removing the 12.4 MB
    /// 4K 420v intermediate write and CPU waitUntilCompleted() from the critical path. `PLAYGLIDE_DEFERRED_COMPOSE=0`
    /// restores eager 420v composition for A/B runs.
    static let deferredComposeEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_DEFERRED_COMPOSE"] != "0"

    /// Tests turn this off to measure the upscaled VT midpoint alone.
    var restoresStaticPixels = true
    /// Exact 2:1 NV12 inputs (4K -> 1080p) shrink on the CPU with SIMD halving adds instead of waking
    /// the GPU for a separate Metal pass. `PLAYGLIDE_HYBRID_CPU_SHRINK=0` keeps Metal for A/B runs.
    var usesCPUDownscale = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_CPU_SHRINK"] != "0"
    /// Single-barrier fused luma+chroma CPU shrink and async 540p forward downscale (`PLAYGLIDE_FUSED_CPU_SHRINK=1`).
    var usesFusedCPUShrink = HybridInterpolator.fusedCPUShrinkEnabled
    /// Optional overrides for deterministic GPU tests without mutating process environment variables.
    var iconEnvelopeOverride: Bool?
    var hudDehaloOverride: Bool?
    var adaptiveCASOverride: Bool?
    var strictFBConsistencyOverride: Bool?
    var identityHybridSitingFixOverride: Bool?
    var hdr10ReferencePQOverride: Bool?
    var mvGridAlignOverride: Bool?
    var motionOOBGuardOverride: Bool?
    var shaderGatherOptOverride: Bool?
    var meNextRefHintOverride: Bool?
    var staticContourGuardOverride: Bool?
    var haloSuppressOverride: Bool?
    var bilateralFlowRescueOverride: Bool?
    var vtBorderGuardOverride: Bool?
    var deferredBGRAComposeOverride: Bool?
    var subpixelMVRefineOverride: Bool?
    var hd1080SharpnessRescueOverride: Bool?
    var hudDehaloV2Override: Bool?
    var chromaStaticAnchorOverride: Bool?
    var specializedSelectMotionOverride: Bool?
    var preVTHUDInpaintOverride: Bool?
    var hudPersistMinAgeOverride: UInt32?

    /// Queries VideoToolbox low-latency interpolation dimension limits on macOS 27+, falling back to macOS 26's
    /// 1080p / 360p bounds when running on macOS 26 or compiling with the Xcode 26 SDK.
    static func lowLatencyLimits(spatialScaleFactor: Int = 1) -> (maximumDimension: Int, maximumPixelCount: Int)? {
        guard VTLowLatencyFrameInterpolationConfiguration.isSupported else { return nil }
        #if compiler(>=6.4)
            if #available(macOS 27.0, *) {
                guard
                    let maximum = VTLowLatencyFrameInterpolationConfiguration.maximumDimension(
                        forSpatialScaleFactor: spatialScaleFactor),
                    let pixels = VTLowLatencyFrameInterpolationConfiguration.maximumPixelCount(
                        forSpatialScaleFactor: spatialScaleFactor),
                    maximum > 0, pixels > 0
                else { return nil }
                return (maximum, pixels)
            }
        #endif
        switch spatialScaleFactor {
        case 1: return (1920, 1920 * 1080)
        case 2: return (640, 640 * 360)
        default: return nil
        }
    }

    /// Checks whether VideoToolbox low-latency temporal interpolation accepts `size` on the current OS.
    /// macOS 27 supports arbitrary even dimensions within `lowLatencyLimits`; macOS 26 validates aspect/size
    /// support via the lightweight `VTLowLatencyFrameInterpolationConfiguration` initializer.
    static func supportsLowLatencySize(
        _ size: VideoSize,
        interpolatedFrames: Int = 1,
        limits: (maximumDimension: Int, maximumPixelCount: Int)? = lowLatencyLimits(spatialScaleFactor: 1),
        validatesConfiguration: Bool? = nil,
        configurationProbe: ((VideoSize, Int) -> Bool)? = nil
    ) -> Bool {
        guard let limits, size.width > 0, size.height > 0,
            max(size.width, size.height) <= limits.maximumDimension,
            size.pixels <= limits.maximumPixelCount
        else { return false }
        let needsProbe: Bool
        if let validatesConfiguration {
            needsProbe = validatesConfiguration
        } else {
            #if compiler(>=6.4)
                if #available(macOS 27.0, *) {
                    needsProbe = false
                } else {
                    needsProbe = true
                }
            #else
                needsProbe = true
            #endif
        }
        guard needsProbe else { return true }
        if let configurationProbe {
            return configurationProbe(size, interpolatedFrames)
        }
        return VTLowLatencyFrameInterpolationConfiguration(
            frameWidth: size.width, frameHeight: size.height,
            numberOfInterpolatedFrames: interpolatedFrames) != nil
    }

    /// The largest even size within VT low-latency's limits that keeps the input aspect ratio.
    /// Passing `maxHeight: 720` (or `PLAYGLIDE_HYBRID_LOW=720`) stays inside Apple Neural Engine
    /// on-chip SRAM without spatial tiling (`SpatialSplitGenericDAG`), cutting VT time from ~12 ms to ~3.5 ms.
    /// Setting `allowIdentity: true` also permits `low == input` for <=1080p inputs so `hd1080` gains zero-copy
    /// 1:1 hybrid HUD locking and 10-bit fused presentation.
    static func lowSize(
        for input: VideoSize,
        maxHeight: Int? = nil,
        allowIdentity: Bool = false,
        limits: (maximumDimension: Int, maximumPixelCount: Int)? = lowLatencyLimits(spatialScaleFactor: 1),
        validatesConfiguration: Bool? = nil,
        configurationProbe: ((VideoSize, Int) -> Bool)? = nil
    ) -> VideoSize? {
        guard let limits, limits.maximumDimension > 0, limits.maximumPixelCount > 0,
            input.width > 0, input.height > 0
        else { return nil }
        let maximum = limits.maximumDimension
        let pixels = limits.maximumPixelCount
        var scale = min(1, Double(maximum) / Double(max(input.width, input.height)))
        scale = min(scale, (Double(pixels) / Double(input.pixels)).squareRoot())
        let envCap = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_LOW"].flatMap(Int.init)
        if let heightCap = envCap ?? maxHeight, heightCap >= 360, heightCap < input.height {
            scale = min(scale, Double(heightCap) / Double(input.height))
        }
        var size = VideoSize(
            width: Int((Double(input.width) * scale / 2).rounded()) * 2,
            height: Int((Double(input.height) * scale / 2).rounded()) * 2)
        if size.width > maximum || size.height > maximum || size.pixels > pixels {
            size = VideoSize(
                width: Int((Double(input.width) * scale / 2).rounded(.down)) * 2,
                height: Int((Double(input.height) * scale / 2).rounded(.down)) * 2)
        }
        guard size.width > 0, size.height > 0 else { return nil }
        let fitsRelative =
            allowIdentity
            ? (size.width <= input.width && size.height <= input.height)
            : (size.width < input.width && size.height < input.height)
        guard fitsRelative else { return nil }
        guard
            supportsLowLatencySize(
                size,
                interpolatedFrames: 1,
                limits: limits,
                validatesConfiguration: validatesConfiguration,
                configurationProbe: configurationProbe)
        else { return nil }
        return size
    }

    static var isMacOS27OrNewer: Bool {
        #if compiler(>=6.4)
            if #available(macOS 27.0, *) {
                return true
            }
        #endif
        return false
    }

    /// Returns 32-aligned `1920×1056` on macOS 27+ when downscaling `>1080p` inputs (`4K` / `1440p`) to
    /// `1920×1080`, eliminating Apple VT's vertical zero-padding border corruption at the source while
    /// leaving macOS 26 (exact 16:9 requirement) and native `1080p` zero-copy identity inputs untouched.
    static func preferredVTLowSize(
        for input: VideoSize,
        baseLow: VideoSize,
        isMacOS27OrNewer: Bool = isMacOS27OrNewer,
        aligned1080Enabled: Bool = vtAligned1080Enabled
    ) -> VideoSize {
        guard aligned1080Enabled, isMacOS27OrNewer,
            input != baseLow,
            baseLow == InputPreset.hd1080.size
        else { return baseLow }
        return Self.alignedHD1080Size
    }

    init(
        size: VideoSize, low requested: VideoSize? = nil, multiplier: Int = 2, detailMode: DetailMode = .configured,
        bidirectionalMotion: Bool = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_BIDIR"] != "0",
        enablesMotionEstimation: Bool? = nil
    ) throws {
        let clampedMultiplier = (multiplier == 3 || multiplier == 4) ? multiplier : 2
        let motionEnabled = enablesMotionEstimation ?? detailMode.usesMotion
        let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        guard let low = requested ?? Self.lowSize(for: size),
            let configuration = VTLowLatencyFrameInterpolationConfiguration(
                frameWidth: low.width, frameHeight: low.height,
                numberOfInterpolatedFrames: clampedMultiplier > 2 ? 2 : 1),
            configuration.supportedPixelFormats.contains(format)
        else {
            throw PipelineError(
                AppText(
                    "混合插帧需要 VT 低延迟 420v 输入：\(size)",
                    "Hybrid interpolation requires 420v input for VideoToolbox Low Latency: \(size)"))
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw PipelineError(AppText("混合插帧需要可用的Metal设备", "Hybrid interpolation requires a Metal device."))
        }
        input = size
        self.low = low
        self.multiplier = clampedMultiplier
        self.detailMode = detailMode
        let usesFullResolutionMotion =
            ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_ME_SCALE"] == "full"
        let upgradedLowMotion =
            !usesFullResolutionMotion
            && ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_L2_ME"] != "0"
            && low.height < 1024 && size.width == 3840 && size.height == 2160
        let motionSize =
            usesFullResolutionMotion
            ? size
            : (upgradedLowMotion ? VideoSize(width: size.width / 2, height: size.height / 2) : low)
        let selectSize = upgradedLowMotion ? motionSize : low
        let usesFullForward = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_BIDIR"] == "full"
        let halfForward =
            !usesFullForward && motionSize.width >= 1280 && motionSize.height >= 720
            && motionSize.width.isMultiple(of: 32) && motionSize.height.isMultiple(of: 4)
        let forwardMotionSize =
            halfForward ? VideoSize(width: motionSize.width / 2, height: motionSize.height / 2) : motionSize
        self.motionSize = motionSize
        self.forwardMotionSize = forwardMotionSize
        self.selectSize = selectSize
        let lazyResources = Self.lazyResourcesEnabled
        if motionEnabled {
            motionSession = try? VTMotionEstimationSession(
                width: UInt32(motionSize.width), height: UInt32(motionSize.height),
                motionVectorSize: .blockSize16x16, useMultiPassSearch: true)
            forwardMotionSession =
                bidirectionalMotion
                ? (try? VTMotionEstimationSession(
                    width: UInt32(forwardMotionSize.width), height: UInt32(forwardMotionSize.height),
                    motionVectorSize: .blockSize16x16, useMultiPassSearch: true))
                : nil
            if lazyResources {
                motionDetailTexture = nil
            } else {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .rgba16Float, width: selectSize.width, height: selectSize.height, mipmapped: false)
                descriptor.storageMode = .private
                descriptor.usage = [.shaderRead, .shaderWrite]
                motionDetailTexture = device.makeTexture(descriptor: descriptor)
            }
        } else {
            motionSession = nil
            forwardMotionSession = nil
            motionDetailTexture = nil
        }
        self.device = device
        self.queue = queue
        let resolvedPipelines = try Self.resolvePipelines(device: device, useCache: lazyResources)
        pipelines = resolvedPipelines.pipelines
        reusedCompiledPipelines = resolvedPipelines.reused
        var cache: CVMetalTextureCache?
        let attributes = [kCVMetalTextureCacheMaximumTextureAgeKey as String: 1.0] as CFDictionary
        guard CVMetalTextureCacheCreate(nil, attributes, device, nil, &cache) == kCVReturnSuccess, let cache else {
            throw PipelineError(AppText("无法创建混合插帧纹理缓存", "Could not create the hybrid interpolation texture cache."))
        }
        self.cache = cache
        var transfer: VTPixelTransferSession?
        guard VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transfer) == noErr, let transfer
        else { throw PipelineError(AppText("无法创建缩图会话", "Could not create the downscaling session.")) }
        self.transfer = transfer
        let sourceRequirements =
            motionSize == low
            ? Self.mergePixelBufferRequirements(
                configuration.sourcePixelBufferAttributes, with: motionSession?.sourcePixelBufferAttributes)
            : configuration.sourcePixelBufferAttributes
        requiredSourceRowAlignment = Self.rowAlignmentRequirement(in: sourceRequirements)
        self.sourceFormat = format
        self.sourceRequirements = sourceRequirements
        sourcePool =
            size == low
            ? nil : try PixelBufferPool(size: low, format: format, requirements: sourceRequirements)
        motionSourcePool =
            upgradedLowMotion && motionEnabled
            ? try PixelBufferPool(
                size: motionSize, format: format, requirements: motionSession?.sourcePixelBufferAttributes ?? [:])
            : nil
        forwardSourcePool =
            forwardMotionSession != nil && forwardMotionSize != motionSize
            ? try PixelBufferPool(
                size: forwardMotionSize, format: format,
                requirements: forwardMotionSession?.sourcePixelBufferAttributes ?? [:])
            : nil
        destinationPool = try PixelBufferPool(
            size: low, format: format, requirements: configuration.destinationPixelBufferAttributes)
        if Self.adaptiveFlowScaleEnabled && size == InputPreset.uhd4K.size
            && low.width == InputPreset.hd1080.size.width && low.height >= Self.alignedHD1080Size.height
            && clampedMultiplier == 2 && motionEnabled,
            let fastConfig = VTLowLatencyFrameInterpolationConfiguration(
                frameWidth: Self.adaptiveFlowScaleSize.width,
                frameHeight: Self.adaptiveFlowScaleSize.height,
                numberOfInterpolatedFrames: 1),
            fastConfig.supportedPixelFormats.contains(format),
            let auxSourcePool = try? PixelBufferPool(
                size: Self.adaptiveFlowScaleSize, format: format,
                requirements: fastConfig.sourcePixelBufferAttributes),
            let auxDestPool = try? PixelBufferPool(
                size: Self.adaptiveFlowScaleSize, format: format,
                requirements: fastConfig.destinationPixelBufferAttributes)
        {
            let auxSession = VTFrameProcessor()
            if (try? auxSession.startSession(configuration: fastConfig)) != nil {
                fastSession = auxSession
                fastSourcePool = auxSourcePool
                fastCleanSourcePool = try? PixelBufferPool(
                    size: Self.adaptiveFlowScaleSize, format: format,
                    requirements: fastConfig.sourcePixelBufferAttributes)
                fastDestinationPool = auxDestPool
            } else {
                fastSession = nil
                fastSourcePool = nil
                fastCleanSourcePool = nil
                fastDestinationPool = nil
            }
        } else {
            fastSession = nil
            fastSourcePool = nil
            fastCleanSourcePool = nil
            fastDestinationPool = nil
        }
        if lazyResources {
            outputPool = nil
            outputNV12Pool = nil
        } else {
            outputPool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
            outputNV12Pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        }
        try session.startSession(configuration: configuration)
    }

    private static func mergePixelBufferRequirements(
        _ base: [String: any Sendable], with extra: [String: any Sendable]?
    ) -> [String: any Sendable] {
        PixelBufferPool.mergeRequirementDictionaries(base, with: extra)
    }

    private static func rowAlignmentRequirement(in attributes: [String: any Sendable]) -> Int {
        max(1, (attributes[kCVPixelBufferBytesPerRowAlignmentKey as String] as? NSNumber)?.intValue ?? 1)
    }

    private static func resolvePipelines(device: any MTLDevice, useCache: Bool) throws -> (
        pipelines: HybridPipelines, reused: Bool
    ) {
        if useCache, let cached = pipelineCache.withLock({ $0[device.registryID] }) {
            return (cached, true)
        }
        let compiled = try makePipelines(device: device)
        if useCache {
            pipelineCache.withLock { $0[device.registryID] = compiled }
        }
        return (compiled, false)
    }

    private static func makeSpecializedSelectMotionPipeline(
        device: any MTLDevice, library: any MTLLibrary, key: SelectMotionSpecKey
    ) throws -> any MTLComputePipelineState {
        let constants = MTLFunctionConstantValues()
        var nv12 = true
        var hasMotion = true
        var hasForwardMotion = key.hasForwardMotion
        var exactTwoX = false
        var sampleMid = key.sampleMid
        var useSpec = true
        var specFlags = key.motionFlags
        var restoreStatic = key.restoresStatic
        var useAnchorMap = key.useAnchorMap
        constants.setConstantValue(&nv12, type: .bool, index: 0)
        constants.setConstantValue(&hasMotion, type: .bool, index: 1)
        constants.setConstantValue(&hasForwardMotion, type: .bool, index: 2)
        constants.setConstantValue(&exactTwoX, type: .bool, index: 3)
        constants.setConstantValue(&sampleMid, type: .bool, index: 4)
        constants.setConstantValue(&useSpec, type: .bool, index: 5)
        constants.setConstantValue(&specFlags, type: .uint, index: 6)
        constants.setConstantValue(&restoreStatic, type: .bool, index: 7)
        constants.setConstantValue(&useAnchorMap, type: .bool, index: 8)
        var chromaticRescue = HybridInterpolator.chromaticRescueEnabled
        constants.setConstantValue(&chromaticRescue, type: .bool, index: 10)
        let function = try library.makeFunction(name: "selectMotion", constantValues: constants)
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
    }

    private static func makePipelines(device: any MTLDevice) throws -> HybridPipelines {
        let loaded = try MetalLibraryLoader.loadLibrary(
            device: device,
            requiredFunctions: [
                "shrinkLuma", "shrinkChroma", "buildStaticAnchorMap", "selectMotion", "merge", "mergeNV12Out",
                "updateHUDPersistMap", "poolPersistOpaque4x", "poolOpqZoneRaw4x", "poolGradZoneSparseTG4x",
                "gateOpqSeedsTG", "dilateMask2DTG", "dilateMask2DSparseTG", "dilateGradH1D",
                "gateOpqSeedsByGradV", "dilateMask1D", "buildHUDInpaintMask", "seedHUDInpaintL1",
                "stampPorterDuffAnchor", "pullPushDownPair", "pullPushUpPair", "finalizeHUDInpaintPair",
            ],
            shaderFile: "HybridShaders.metal")
        let library = loaded.library
        func pipeline(
            _ name: String, nv12: Bool, hasMotion: Bool = false, hasForwardMotion: Bool = false,
            exactTwoX: Bool = false, sampleMid: Bool = false
        ) throws -> any MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var nv12 = nv12
            var hasMotion = hasMotion
            var hasForwardMotion = hasForwardMotion
            var exactTwoX = exactTwoX
            var sampleMid = sampleMid
            var useSpec = false
            var specFlags: UInt32 = 0
            var restoreStatic = true
            var useAnchorMap = false
            constants.setConstantValue(&nv12, type: .bool, index: 0)
            constants.setConstantValue(&hasMotion, type: .bool, index: 1)
            constants.setConstantValue(&hasForwardMotion, type: .bool, index: 2)
            constants.setConstantValue(&exactTwoX, type: .bool, index: 3)
            constants.setConstantValue(&sampleMid, type: .bool, index: 4)
            constants.setConstantValue(&useSpec, type: .bool, index: 5)
            constants.setConstantValue(&specFlags, type: .uint, index: 6)
            constants.setConstantValue(&restoreStatic, type: .bool, index: 7)
            constants.setConstantValue(&useAnchorMap, type: .bool, index: 8)
            var chromaticRescue = HybridInterpolator.chromaticRescueEnabled
            constants.setConstantValue(&chromaticRescue, type: .bool, index: 10)
            return try device.makeComputePipelineState(
                function: try library.makeFunction(name: name, constantValues: constants))
        }
        func anchorPipeline(chromaContrast: Bool) throws -> any MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var chroma = chromaContrast
            constants.setConstantValue(&chroma, type: .bool, index: 9)
            let function = try library.makeFunction(name: "buildStaticAnchorMap", constantValues: constants)
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = function
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
            return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        }
        var prewarmedSelect: [SelectMotionSpecKey: any MTLComputePipelineState] = [:]
        if Self.specializedSelectMotionEnabled {
            let baseFlags =
                (Self.hudDehaloEnabled ? 8 : 0) | (Self.shaderSafeFiniteEnabled ? 16 : 0)
                | (Self.strictFBConsistencyEnabled ? 32 : 0) | (Self.mvGridAlignEnabled ? 64 : 0)
                | (Self.motionOOBGuardEnabled ? 256 : 0) | (Self.staticContourGuardEnabled ? 512 : 0)
                | (Self.subpixelMVRefineEnabled ? 2048 : 0) | (Self.chromaStaticAnchorEnabled ? 16384 : 0)
            let hdrModeBits = PreviewImageRenderer.hdr10ShaderModeBits(
                referencePQ: PreviewImageRenderer.hdr10ReferencePQEnabled)
            for hdrBits in [0, hdrModeBits] {
                for sampledMid in [false, true] {
                    let hd1080Rescue = !sampledMid && Self.hd1080SharpnessRescueEnabled
                    let biRescue = (sampledMid && Self.bilateralFlowRescueEnabled) || hd1080Rescue
                    for preVTBit in [0, 32768] {
                        let flags = UInt32(
                            baseFlags | hdrBits | preVTBit | (biRescue ? 1024 : 0) | (hd1080Rescue ? 4096 : 0))
                        let key = SelectMotionSpecKey(
                            hasForwardMotion: true, sampleMid: sampledMid, useAnchorMap: true,
                            restoresStatic: true, motionFlags: flags)
                        if let pso = try? makeSpecializedSelectMotionPipeline(
                            device: device, library: library, key: key)
                        {
                            prewarmedSelect[key] = pso
                        }
                    }
                }
            }
        }
        func simpleCompute(_ name: String) throws -> any MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw PipelineError(AppText("缺少混合插帧着色器内核：\(name)", "Missing hybrid shader kernel: \(name)."))
            }
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = fn
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
            return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        }
        return HybridPipelines(
            loadedFromPrecompiledMetallib: loaded.precompiled,
            library: library,
            shrinkLuma: try pipeline("shrinkLuma", nv12: true),
            shrinkChroma: try pipeline("shrinkChroma", nv12: true),
            buildStaticAnchorMapLuma: try anchorPipeline(chromaContrast: false),
            buildStaticAnchorMapChroma: try anchorPipeline(chromaContrast: true),
            updateHUDPersistMap: try simpleCompute("updateHUDPersistMap"),
            poolPersistOpaque4x: try simpleCompute("poolPersistOpaque4x"),
            poolOpqZoneRaw4x: try simpleCompute("poolOpqZoneRaw4x"),
            poolGradZoneSparseTG4x: try simpleCompute("poolGradZoneSparseTG4x"),
            gateOpqSeedsTG: try simpleCompute("gateOpqSeedsTG"),
            dilateMask2DTG: try simpleCompute("dilateMask2DTG"),
            dilateMask2DSparseTG: try simpleCompute("dilateMask2DSparseTG"),
            dilateGradH1D: try simpleCompute("dilateGradH1D"),
            gateOpqSeedsByGradV: try simpleCompute("gateOpqSeedsByGradV"),
            dilateMask1D: try simpleCompute("dilateMask1D"),
            buildHUDInpaintMask: try simpleCompute("buildHUDInpaintMask"),
            seedHUDInpaintL1: try simpleCompute("seedHUDInpaintL1"),
            pullPushDownPair: try simpleCompute("pullPushDownPair"),
            pullPushUpPair: try simpleCompute("pullPushUpPair"),
            finalizeHUDInpaintPair: try simpleCompute("finalizeHUDInpaintPair"),
            stampPorterDuffAnchor: try simpleCompute("stampPorterDuffAnchor"),
            selectMotion: try pipeline("selectMotion", nv12: true, hasMotion: true, hasForwardMotion: false),
            selectMotionBidir: try pipeline("selectMotion", nv12: true, hasMotion: true, hasForwardMotion: true),
            selectMotionSampleMid: try pipeline(
                "selectMotion", nv12: true, hasMotion: true, hasForwardMotion: false, sampleMid: true),
            selectMotionBidirSampleMid: try pipeline(
                "selectMotion", nv12: true, hasMotion: true, hasForwardMotion: true, sampleMid: true),
            specializedSelectMotion: SelectMotionPipelineCache(prewarmedSelect),
            mergeNV12: try pipeline("merge", nv12: true, hasMotion: false),
            mergeBGRA: try pipeline("merge", nv12: false, hasMotion: false),
            mergeDetailNV12: try pipeline("merge", nv12: true, hasMotion: true),
            mergeDetailBGRA: try pipeline("merge", nv12: false, hasMotion: true),
            mergeNV12Out: try pipeline("mergeNV12Out", nv12: true, hasMotion: false, exactTwoX: false),
            mergeDetailNV12Out: try pipeline("mergeNV12Out", nv12: true, hasMotion: true, exactTwoX: false),
            mergeNV12Out2x: try pipeline("mergeNV12Out", nv12: true, hasMotion: false, exactTwoX: true),
            mergeDetailNV12Out2x: try pipeline("mergeNV12Out", nv12: true, hasMotion: true, exactTwoX: true))
    }

    private func resolveSourcePool() throws -> PixelBufferPool {
        if let existing = sourcePool { return existing }
        let pool = try PixelBufferPool(size: low, format: sourceFormat, requirements: sourceRequirements)
        sourcePool = pool
        return pool
    }

    private func resolveOutputPool(nv12: Bool) throws -> PixelBufferPool {
        if nv12 {
            if let existing = outputNV12Pool { return existing }
            let pool = try PixelBufferPool(size: input, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            outputNV12Pool = pool
            return pool
        }
        if let existing = outputPool { return existing }
        let pool = try PixelBufferPool(size: input, format: kCVPixelFormatType_32BGRA)
        outputPool = pool
        return pool
    }

    private func resolveMotionDetailTexture() -> (any MTLTexture)? {
        guard detailMode.usesMotion else { return nil }
        if let existing = motionDetailTexture { return existing }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: selectSize.width, height: selectSize.height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let created = device.makeTexture(descriptor: descriptor)
        motionDetailTexture = created
        return created
    }

    private func resolveMotionAnchorTexture() -> (any MTLTexture)? {
        if let existing = motionAnchorTexture { return existing }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: selectSize.width, height: selectSize.height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let created = device.makeTexture(descriptor: descriptor)
        motionAnchorTexture = created
        return created
    }

    private func resolveMotionAnchorScratchTexture() -> (any MTLTexture)? {
        if let existing = motionAnchorScratchTexture { return existing }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: selectSize.width, height: selectSize.height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let created = device.makeTexture(descriptor: descriptor)
        motionAnchorScratchTexture = created
        return created
    }

    private func resolveSelectMotionPipeline(
        hasForwardMotion: Bool, sampleMid: Bool, useAnchorMap: Bool, restoresStatic: Bool, motionFlags: Int
    ) -> any MTLComputePipelineState {
        let useSpecialized = specializedSelectMotionOverride ?? Self.specializedSelectMotionEnabled
        if useSpecialized {
            let key = SelectMotionSpecKey(
                hasForwardMotion: hasForwardMotion, sampleMid: sampleMid, useAnchorMap: useAnchorMap,
                restoresStatic: restoresStatic, motionFlags: UInt32(motionFlags))
            if let cached = pipelines.specializedSelectMotion.lookup(key) {
                return cached
            }
            if let compiled = try? Self.makeSpecializedSelectMotionPipeline(
                device: device, library: pipelines.library, key: key)
            {
                pipelines.specializedSelectMotion.insert(key, value: compiled)
                return compiled
            }
        }
        if sampleMid {
            return hasForwardMotion ? selectMotionBidirSampleMid : selectMotionSampleMid
        }
        return hasForwardMotion ? selectMotionBidir : selectMotion
    }

    private func encodeSelectMotionPass(
        encoder: any MTLComputeCommandEncoder,
        lowA: (luma: any MTLTexture, chroma: any MTLTexture),
        lowB: (luma: any MTLTexture, chroma: any MTLTexture),
        lowMidLuma: any MTLTexture,
        lowMidChroma: any MTLTexture,
        motionTexture: any MTLTexture,
        forwardMotionTexture: (any MTLTexture)?,
        fullALuma: any MTLTexture,
        fullBLuma: any MTLTexture,
        detailOut: any MTLTexture,
        activeSelectLow: VideoSize,
        sampledMid: Bool,
        staticContourGuard: Bool,
        hd1080SharpnessRescue: Bool,
        bilateralFlowRescue: Bool,
        chromaStaticAnchor: Bool,
        motionFlags: Int,
        anchorTarget: (any MTLTexture)? = nil,
        preVTHUDInpaintApplied: Bool = false,
        selectPairIDs: (ObjectIdentifier, ObjectIdentifier)? = nil,
        weights: inout SIMD4<Float>,
        motionParams: inout SIMD4<Float>
    ) -> [Any] {
        var retainedExtra: [Any] = []
        let useSpecialized = specializedSelectMotionOverride ?? Self.specializedSelectMotionEnabled
        let exactAnchorGrid =
            activeSelectLow == selectSize
            && selectSize.width == motionTexture.width * 16
            && selectSize.height == motionTexture.height * 16
        let wantsAnchorMap =
            useSpecialized && exactAnchorGrid
            && (staticContourGuard || hd1080SharpnessRescue || (sampledMid && bilateralFlowRescue))
        let anchorTexture = wantsAnchorMap ? (anchorTarget ?? resolveMotionAnchorTexture()) : nil
        if let anchorTexture {
            let wantsPreVT = supportsAdaptiveFlowScale && (preVTHUDInpaintOverride ?? Self.preVTHUDInpaintEnabled)
            let persistPair = wantsPreVT ? resolveHUDPersistTextures() : nil
            let shouldAdvancePersist: Bool
            if let pairIDs = selectPairIDs, let lastIDs = lastHUDPersistPairIDs, lastIDs == pairIDs {
                shouldAdvancePersist = false
            } else {
                shouldAdvancePersist = persistPair != nil
            }
            let activeMinAge = hudPersistMinAgeOverride ?? Self.hudPersistMinAge
            let anchorPersistTex = persistPair.map { shouldAdvancePersist ? $0.read : $0.write } ?? lowA.luma
            var persistMinAge: UInt32 = (preVTHUDInpaintApplied && persistPair != nil) ? activeMinAge : 256
            let activeCleanPair: (ActivePreVTCleanPair, Planes, Planes, any MTLTexture)?
            if preVTHUDInpaintApplied,
                let pairIDs = selectPairIDs,
                let clean = lastPreVTCleanPair, clean.pairIDs == pairIDs,
                let scratch = resolveMotionAnchorScratchTexture(),
                let cleanA = try? planes(clean.previous, size: clean.size),
                let cleanB = try? planes(clean.current, size: clean.size)
            {
                activeCleanPair = (clean, cleanA, cleanB, scratch)
            } else {
                activeCleanPair = nil
            }
            let rawAnchorDest = activeCleanPair?.3 ?? anchorTexture
            encoder.setComputePipelineState(
                chromaStaticAnchor ? pipelines.buildStaticAnchorMapChroma : pipelines.buildStaticAnchorMapLuma)
            encoder.setTexture(lowA.luma, index: 0)
            encoder.setTexture(lowA.chroma, index: 1)
            encoder.setTexture(lowB.luma, index: 2)
            encoder.setTexture(lowB.chroma, index: 3)
            encoder.setTexture(rawAnchorDest, index: 4)
            encoder.setTexture(anchorPersistTex, index: 5)
            encoder.setBytes(&persistMinAge, length: MemoryLayout<UInt32>.stride, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: selectSize.width, height: selectSize.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            if shouldAdvancePersist, let (prevPersist, nextPersist) = persistPair {
                var sceneMode: UInt32 = (lastSceneMoving ? 1 : 0) | (hudPersistNeedsClear ? 2 : 0)
                encoder.setComputePipelineState(pipelines.updateHUDPersistMap)
                encoder.setTexture(lowA.luma, index: 0)
                encoder.setTexture(lowA.chroma, index: 1)
                encoder.setTexture(lowB.luma, index: 2)
                encoder.setTexture(lowB.chroma, index: 3)
                encoder.setTexture(rawAnchorDest, index: 4)
                encoder.setTexture(prevPersist, index: 5)
                encoder.setTexture(nextPersist, index: 6)
                encoder.setBytes(&sceneMode, length: MemoryLayout<UInt32>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: selectSize.width, height: selectSize.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                hudPersistReadIndex = 1 - hudPersistReadIndex
                hudPersistNeedsClear = false
                lastHUDPersistPairIDs = selectPairIDs
                if lastSceneMoving {
                    hudPersistMovingFrames = min(255, hudPersistMovingFrames + 1)
                }
            }
            if let (clean, cleanA, cleanB, scratch) = activeCleanPair {
                encoder.setComputePipelineState(pipelines.stampPorterDuffAnchor)
                encoder.setTexture(lowA.luma, index: 0)
                encoder.setTexture(lowA.chroma, index: 1)
                encoder.setTexture(lowB.luma, index: 2)
                encoder.setTexture(lowB.chroma, index: 3)
                encoder.setTexture(cleanA.luma, index: 4)
                encoder.setTexture(cleanA.chroma, index: 5)
                encoder.setTexture(cleanB.luma, index: 6)
                encoder.setTexture(cleanB.chroma, index: 7)
                encoder.setTexture(clean.dilatedMask, index: 8)
                encoder.setTexture(scratch, index: 9)
                encoder.setTexture(anchorTexture, index: 10)
                encoder.dispatchThreads(
                    MTLSize(width: selectSize.width, height: selectSize.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                retainedExtra.append(contentsOf: [clean.previous, clean.current, cleanA, cleanB] as [Any])
            }
        }
        let selectPipeline = resolveSelectMotionPipeline(
            hasForwardMotion: forwardMotionTexture != nil, sampleMid: sampledMid,
            useAnchorMap: anchorTexture != nil, restoresStatic: restoresStaticPixels, motionFlags: motionFlags)
        encoder.setComputePipelineState(selectPipeline)
        encoder.setTexture(lowA.luma, index: 0)
        encoder.setTexture(lowA.chroma, index: 1)
        encoder.setTexture(lowB.luma, index: 2)
        encoder.setTexture(lowB.chroma, index: 3)
        encoder.setTexture(lowMidLuma, index: 4)
        encoder.setTexture(motionTexture, index: 5)
        encoder.setTexture(detailOut, index: 6)
        if let forwardMotionTexture { encoder.setTexture(forwardMotionTexture, index: 7) }
        encoder.setTexture(fullALuma, index: 8)
        encoder.setTexture(fullBLuma, index: 9)
        if let anchorTexture { encoder.setTexture(anchorTexture, index: 10) }
        if sampledMid && Self.chromaticRescueEnabled { encoder.setTexture(lowMidChroma, index: 11) }
        encoder.setBytes(&weights, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
        encoder.setBytes(&motionParams, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: selectSize.width, height: selectSize.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        return retainedExtra
    }

    /// Deterministically ends active VideoToolbox sessions once (idempotent with `deinit`).
    func endSessions() {
        let (exchanged, _) = sessionsEnded.compareExchange(
            expected: false, desired: true, ordering: .acquiringAndReleasing)
        guard exchanged else { return }
        motionEpochBox.advance()
        fastSession?.endSession()
        session.endSession()
    }

    /// Cancels any pending motion-estimation continuation checks for the current epoch.
    func cancelPendingMotionEstimation() {
        motionEpochBox.advance()
    }

    deinit {
        endSessions()
    }

    func reset() {
        motionEpochBox.advance()
        cachedLow.removeAll()
        cachedFastLow.removeAll()
        cachedMotionLow.removeAll()
        cachedForwardLow.removeAll()
        lastMotionCurrentBufferID = nil
        lastMotionUsedReferenceHint = false
        hudPersistNeedsClear = true
        hudPersistMovingFrames = 0
        lastSceneMoving = false
        lastPanMoving = false
        lastPanCalmPairs = 0
        lastHUDPersistPairIDs = nil
        lastPreVTCleanPair = nil
        motionDetailPool?.invalidateAll()
        CVMetalTextureCacheFlush(cache, 0)
    }

    func recordSceneMotion(isMoving: Bool) {
        lastSceneMoving = isMoving
        if isMoving {
            lastPanMoving = true
            lastPanCalmPairs = 0
        } else {
            lastPanMoving = false
            lastPanCalmPairs = 0
        }
    }

    func recordSceneMotion(panP80: Float) {
        lastSceneMoving = panP80 >= 0.002
        if lastPanMoving {
            if panP80 <= 0.002 {
                lastPanCalmPairs += 1
                if lastPanCalmPairs >= 2 {
                    lastPanMoving = false
                    lastPanCalmPairs = 0
                }
            } else {
                lastPanCalmPairs = 0
            }
        } else if panP80 >= 0.004 {
            lastPanMoving = true
            lastPanCalmPairs = 0
        }
    }

    private func resolveHUDPersistTextures() -> (read: any MTLTexture, write: any MTLTexture)? {
        if hudPersistTextures.count < 2 {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: selectSize.width, height: selectSize.height, mipmapped: false)
            desc.storageMode = .private
            desc.usage = [.shaderRead, .shaderWrite]
            guard let t0 = device.makeTexture(descriptor: desc), let t1 = device.makeTexture(descriptor: desc) else {
                return nil
            }
            hudPersistTextures = [t0, t1]
            hudPersistReadIndex = 0
            hudPersistNeedsClear = true
        }
        return (hudPersistTextures[hudPersistReadIndex], hudPersistTextures[1 - hudPersistReadIndex])
    }

    private func resolveHUDInpaintPyramid(for target: VideoSize) -> HUDInpaintPyramid? {
        if let existing = hudInpaintPyramids[target] { return existing }
        // Starts directly at half-res L1 (w/2 x h/2) down to L6 (w/64 x h/64), eliminating full-res
        // L0 rgba8Unorm allocation and cutting VRAM traffic by 4.5x!
        let dims: [(Int, Int)] = [
            (max(2, target.width / 2), max(2, target.height / 2)),
            (max(2, target.width / 4), max(2, target.height / 4)),
            (max(2, target.width / 8), max(2, target.height / 8)),
            (max(2, target.width / 16), max(2, target.height / 16)),
            (max(2, target.width / 32), max(2, target.height / 32)),
            (max(2, target.width / 64), max(2, target.height / 64)),
        ]
        func makePriv(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int) -> (any MTLTexture)? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: fmt, width: w, height: h, mipmapped: false)
            desc.storageMode = .private
            desc.usage = [.shaderRead, .shaderWrite]
            return device.makeTexture(descriptor: desc)
        }
        let zw = max(2, (target.width + 3) / 4)
        let zh = max(2, (target.height + 3) / 4)
        guard let opqZoneRaw = makePriv(.r8Unorm, zw, zh),
            let opqZoneSeed = makePriv(.r8Unorm, zw, zh),
            let opqZoneHoriz = makePriv(.r8Unorm, zw, zh),
            let opqZoneFinal = makePriv(.r8Unorm, zw, zh),
            let gradZoneRaw = makePriv(.rgba8Unorm, zw, zh),
            let gradZoneHoriz = makePriv(.rgba8Unorm, zw, zh),
            let maskRaw = makePriv(.r8Unorm, target.width, target.height),
            let maskH = makePriv(.r8Unorm, target.width, target.height),
            let maskDil = makePriv(.r8Unorm, target.width, target.height)
        else { return nil }
        var pA: [any MTLTexture] = []
        var pB: [any MTLTexture] = []
        for (w, h) in dims {
            guard let a = makePriv(.rgba8Unorm, w, h), let b = makePriv(.rgba8Unorm, w, h) else { return nil }
            pA.append(a)
            pB.append(b)
        }
        var uA: [any MTLTexture] = []
        var uB: [any MTLTexture] = []
        for (w, h) in dims.dropLast() {
            guard let a = makePriv(.rgba8Unorm, w, h), let b = makePriv(.rgba8Unorm, w, h) else { return nil }
            uA.append(a)
            uB.append(b)
        }
        let created = HUDInpaintPyramid(
            size: target, opqZoneRaw: opqZoneRaw, opqZoneSeed: opqZoneSeed, opqZoneHoriz: opqZoneHoriz,
            opqZoneFinal: opqZoneFinal, gradZoneRaw: gradZoneRaw, gradZoneHoriz: gradZoneHoriz,
            maskRaw: maskRaw, maskH: maskH, maskDil: maskDil,
            pyrA: pA, pyrB: pB, pushA: uA, pushB: uB)
        hudInpaintPyramids[target] = created
        return created
    }

    private func resolveCleanSourcePool(for target: VideoSize) -> PixelBufferPool? {
        if target == Self.adaptiveFlowScaleSize {
            return fastCleanSourcePool
        }
        if target == low {
            if let existing = lowCleanSourcePool { return existing }
            let created = try? PixelBufferPool(size: low, format: sourceFormat, requirements: sourceRequirements)
            lowCleanSourcePool = created
            return created
        }
        return nil
    }

    struct BatchedFastLowPairResult {
        let previousLow1080: CVReadOnlyPixelBuffer
        let currentLow1080: CVReadOnlyPixelBuffer
        let fastPrevious: CVReadOnlyPixelBuffer
        let fastCurrent: CVReadOnlyPixelBuffer
        let vtPrevious: CVReadOnlyPixelBuffer
        let vtCurrent: CVReadOnlyPixelBuffer
        let preVTHUDInpaintApplied: Bool
        let commandBufferCount: Int
    }

    /// Encodes all 19 Pre-VT HUD inpaint compute dispatches into a serial compute encoder. Shared identically
    /// between standalone `inpaintLowPair` and batched `prepareFastLowPairBatched` for bit-exact parity.
    private func encodeHUDInpaintPair(
        into encoder: any MTLComputeCommandEncoder,
        persistTex: any MTLTexture,
        lowALuma: any MTLTexture, lowAChroma: any MTLTexture,
        lowBLuma: any MTLTexture, lowBChroma: any MTLTexture,
        refALuma: any MTLTexture, refAChroma: any MTLTexture,
        refBLuma: any MTLTexture, refBChroma: any MTLTexture,
        target: VideoSize, pyramid: HUDInpaintPyramid,
        minAge activeMinAge: UInt32, dilateRadius: Int32,
        outAY: any MTLTexture, outAC: any MTLTexture,
        outBY: any MTLTexture, outBC: any MTLTexture
    ) {
        let half = VideoSize(width: target.width / 2, height: target.height / 2)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        var minAge: UInt32 = activeMinAge
        let zoneGrid = MTLSize(width: pyramid.opqZoneRaw.width, height: pyramid.opqZoneRaw.height, depth: 1)
        let fullGrid = MTLSize(width: target.width, height: target.height, depth: 1)
        if isPreVTSparseGradEnabled && dilateRadius >= 0 && dilateRadius <= 3 {
            let zoneGroups = MTLSize(
                width: (zoneGrid.width + 15) / 16, height: (zoneGrid.height + 15) / 16, depth: 1)
            let fullGroups = MTLSize(
                width: (fullGrid.width + 15) / 16, height: (fullGrid.height + 15) / 16, depth: 1)
            var lowSize = SIMD2<UInt32>(UInt32(target.width), UInt32(target.height))
            encoder.setComputePipelineState(pipelines.poolOpqZoneRaw4x)
            encoder.setTexture(persistTex, index: 0)
            encoder.setTexture(pyramid.opqZoneRaw, index: 1)
            encoder.setBytes(&minAge, length: MemoryLayout<UInt32>.stride, index: 0)
            encoder.setBytes(&lowSize, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 1)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)

            encoder.setComputePipelineState(pipelines.poolGradZoneSparseTG4x)
            encoder.setTexture(pyramid.opqZoneRaw, index: 0)
            encoder.setTexture(lowALuma, index: 1)
            encoder.setTexture(lowAChroma, index: 2)
            encoder.setTexture(lowBLuma, index: 3)
            encoder.setTexture(lowBChroma, index: 4)
            encoder.setTexture(pyramid.gradZoneRaw, index: 5)
            encoder.dispatchThreadgroups(zoneGroups, threadsPerThreadgroup: tg)

            encoder.setComputePipelineState(pipelines.gateOpqSeedsTG)
            encoder.setTexture(pyramid.gradZoneRaw, index: 0)
            encoder.setTexture(pyramid.opqZoneRaw, index: 1)
            encoder.setTexture(pyramid.opqZoneSeed, index: 2)
            encoder.dispatchThreadgroups(zoneGroups, threadsPerThreadgroup: tg)

            var zoneRadius: Int32 = 2
            encoder.setComputePipelineState(pipelines.dilateMask2DTG)
            encoder.setTexture(pyramid.opqZoneSeed, index: 0)
            encoder.setTexture(pyramid.opqZoneFinal, index: 1)
            encoder.setBytes(&zoneRadius, length: MemoryLayout<Int32>.stride, index: 0)
            encoder.dispatchThreadgroups(zoneGroups, threadsPerThreadgroup: tg)

            encoder.setComputePipelineState(pipelines.buildHUDInpaintMask)
            encoder.setTexture(refALuma, index: 0)
            encoder.setTexture(refAChroma, index: 1)
            encoder.setTexture(refBLuma, index: 2)
            encoder.setTexture(refBChroma, index: 3)
            encoder.setTexture(persistTex, index: 4)
            encoder.setTexture(pyramid.opqZoneFinal, index: 5)
            encoder.setTexture(pyramid.maskRaw, index: 6)
            encoder.setBytes(&minAge, length: MemoryLayout<UInt32>.stride, index: 0)
            encoder.dispatchThreads(fullGrid, threadsPerThreadgroup: tg)

            var maskRadius = dilateRadius
            encoder.setComputePipelineState(pipelines.dilateMask2DSparseTG)
            encoder.setTexture(pyramid.maskRaw, index: 0)
            encoder.setTexture(pyramid.opqZoneFinal, index: 1)
            encoder.setTexture(pyramid.maskDil, index: 2)
            encoder.setBytes(&maskRadius, length: MemoryLayout<Int32>.stride, index: 0)
            encoder.dispatchThreadgroups(fullGroups, threadsPerThreadgroup: tg)
        } else {
            encoder.setComputePipelineState(pipelines.poolPersistOpaque4x)
            encoder.setTexture(persistTex, index: 0)
            encoder.setTexture(lowALuma, index: 1)
            encoder.setTexture(lowAChroma, index: 2)
            encoder.setTexture(lowBLuma, index: 3)
            encoder.setTexture(lowBChroma, index: 4)
            encoder.setTexture(pyramid.opqZoneRaw, index: 5)
            encoder.setTexture(pyramid.gradZoneRaw, index: 6)
            encoder.setBytes(&minAge, length: MemoryLayout<UInt32>.stride, index: 0)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)

            var gH = SIMD4<Int32>(1, 0, 3, 0)
            var gV = SIMD4<Int32>(0, 1, 3, 0)
            encoder.setComputePipelineState(pipelines.dilateGradH1D)
            encoder.setTexture(pyramid.gradZoneRaw, index: 0)
            encoder.setTexture(pyramid.gradZoneHoriz, index: 1)
            encoder.setBytes(&gH, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)

            encoder.setComputePipelineState(pipelines.gateOpqSeedsByGradV)
            encoder.setTexture(pyramid.gradZoneHoriz, index: 0)
            encoder.setTexture(pyramid.opqZoneRaw, index: 1)
            encoder.setTexture(pyramid.opqZoneSeed, index: 2)
            encoder.setBytes(&gV, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)

            var zH = SIMD4<Int32>(1, 0, 2, 0)
            var zV = SIMD4<Int32>(0, 1, 2, 0)
            encoder.setComputePipelineState(pipelines.dilateMask1D)
            encoder.setTexture(pyramid.opqZoneSeed, index: 0)
            encoder.setTexture(pyramid.opqZoneHoriz, index: 1)
            encoder.setBytes(&zH, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)
            encoder.setTexture(pyramid.opqZoneHoriz, index: 0)
            encoder.setTexture(pyramid.opqZoneFinal, index: 1)
            encoder.setBytes(&zV, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(zoneGrid, threadsPerThreadgroup: tg)

            encoder.setComputePipelineState(pipelines.buildHUDInpaintMask)
            encoder.setTexture(refALuma, index: 0)
            encoder.setTexture(refAChroma, index: 1)
            encoder.setTexture(refBLuma, index: 2)
            encoder.setTexture(refBChroma, index: 3)
            encoder.setTexture(persistTex, index: 4)
            encoder.setTexture(pyramid.opqZoneFinal, index: 5)
            encoder.setTexture(pyramid.maskRaw, index: 6)
            encoder.setBytes(&minAge, length: MemoryLayout<UInt32>.stride, index: 0)
            encoder.dispatchThreads(fullGrid, threadsPerThreadgroup: tg)

            var dH = SIMD4<Int32>(1, 0, dilateRadius, 0)
            var dV = SIMD4<Int32>(0, 1, dilateRadius, 0)
            encoder.setComputePipelineState(pipelines.dilateMask1D)
            encoder.setTexture(pyramid.maskRaw, index: 0)
            encoder.setTexture(pyramid.maskH, index: 1)
            encoder.setBytes(&dH, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(fullGrid, threadsPerThreadgroup: tg)
            encoder.setTexture(pyramid.maskH, index: 0)
            encoder.setTexture(pyramid.maskDil, index: 1)
            encoder.setBytes(&dV, length: MemoryLayout<SIMD4<Int32>>.stride, index: 0)
            encoder.dispatchThreads(fullGrid, threadsPerThreadgroup: tg)
        }

        let halfGrid = MTLSize(width: half.width, height: half.height, depth: 1)
        encoder.setComputePipelineState(pipelines.seedHUDInpaintL1)
        encoder.setTexture(lowALuma, index: 0)
        encoder.setTexture(lowAChroma, index: 1)
        encoder.setTexture(lowBLuma, index: 2)
        encoder.setTexture(lowBChroma, index: 3)
        encoder.setTexture(pyramid.maskDil, index: 4)
        encoder.setTexture(pyramid.pyrA[0], index: 5)
        encoder.setTexture(pyramid.pyrB[0], index: 6)
        encoder.dispatchThreads(halfGrid, threadsPerThreadgroup: tg)

        encoder.setComputePipelineState(pipelines.pullPushDownPair)
        for lvl in 0..<(pyramid.pyrA.count - 1) {
            let cw = pyramid.pyrA[lvl + 1].width
            let ch = pyramid.pyrA[lvl + 1].height
            let grid = MTLSize(width: cw, height: ch, depth: 1)
            encoder.setTexture(pyramid.pyrA[lvl], index: 0)
            encoder.setTexture(pyramid.pyrA[lvl + 1], index: 1)
            encoder.setTexture(pyramid.pyrB[lvl], index: 2)
            encoder.setTexture(pyramid.pyrB[lvl + 1], index: 3)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tg)
        }
        encoder.setComputePipelineState(pipelines.pullPushUpPair)
        for idx in stride(from: pyramid.pushA.count - 1, through: 0, by: -1) {
            let coarseA = (idx == pyramid.pushA.count - 1) ? pyramid.pyrA[idx + 1] : pyramid.pushA[idx + 1]
            let coarseB = (idx == pyramid.pushB.count - 1) ? pyramid.pyrB[idx + 1] : pyramid.pushB[idx + 1]
            let grid = MTLSize(width: pyramid.pyrA[idx].width, height: pyramid.pyrA[idx].height, depth: 1)
            encoder.setTexture(pyramid.pyrA[idx], index: 0)
            encoder.setTexture(coarseA, index: 1)
            encoder.setTexture(pyramid.pushA[idx], index: 2)
            encoder.setTexture(pyramid.pyrB[idx], index: 3)
            encoder.setTexture(coarseB, index: 4)
            encoder.setTexture(pyramid.pushB[idx], index: 5)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tg)
        }
        encoder.setComputePipelineState(pipelines.finalizeHUDInpaintPair)
        encoder.setTexture(lowALuma, index: 0)
        encoder.setTexture(lowAChroma, index: 1)
        encoder.setTexture(lowBLuma, index: 2)
        encoder.setTexture(lowBChroma, index: 3)
        encoder.setTexture(pyramid.maskDil, index: 4)
        encoder.setTexture(pyramid.pushA[0], index: 5)
        encoder.setTexture(pyramid.pushB[0], index: 6)
        encoder.setTexture(outAY, index: 7)
        encoder.setTexture(outAC, index: 8)
        encoder.setTexture(outBY, index: 9)
        encoder.setTexture(outBC, index: 10)
        encoder.dispatchThreads(halfGrid, threadsPerThreadgroup: tg)
    }

    /// Single-command-buffer Pre-VT preparation for fast-pan (`720p`) pairs (enabled by default; opt out via
    /// `PLAYGLIDE_PREVT_BATCH_CMD=0`): batches uncached `4K -> 1056p` shrink (when `existing*Low` are nil and GPU
    /// shrink applies), uncached `1056p -> 720p` shrink, and HUD Pull-Push inpainting into one serial
    /// `MTLCommandBuffer` and one `waitUntilCompleted()`. Publishes caches only after GPU completion and returns nil
    /// on any fallback path.
    func prepareFastLowPairBatched(
        previous: VideoFrame, current: VideoFrame,
        existingPreviousLow: CVReadOnlyPixelBuffer? = nil,
        existingCurrentLow: CVReadOnlyPixelBuffer? = nil
    ) -> BatchedFastLowPairResult? {
        guard isPreVTBatchCommandEnabled, let fastSourcePool else { return nil }
        let fastTarget = Self.adaptiveFlowScaleSize
        let lowHalf = VideoSize(width: low.width / 2, height: low.height / 2)
        let fastHalf = VideoSize(width: fastTarget.width / 2, height: fastTarget.height / 2)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let canBatchGPUPrimaryLow =
            input != low && motionSourcePool == nil
            && !(usesCPUDownscale && input.width == low.width * 2 && input.height == low.height * 2)

        var retained: [Any] = []

        // 1. Resolve primary low1080 buffers (either already prepared, cached, or queued for GPU shrink).
        func resolveLow(_ frame: VideoFrame, existing: CVReadOnlyPixelBuffer?) -> (
            ready: CVReadOnlyPixelBuffer?, mutable: ExclusiveMutableBuffer?,
            tex: (luma: any MTLTexture, chroma: any MTLTexture),
            gpuSrc: (source: Source, chroma: any MTLTexture)?,
            cacheHit: Bool, cacheMiss: Bool
        )? {
            if let existing {
                guard let mapped = try? planes(existing, size: low) else { return nil }
                retained.append(mapped)
                return (existing, nil, (mapped.luma, mapped.chroma), nil, false, false)
            }
            if let hit = cachedLow.first(where: { $0.source === frame.pixelBuffer }) {
                guard let mapped = try? planes(hit.low, size: low) else { return nil }
                retained.append(mapped)
                return (hit.low, nil, (mapped.luma, mapped.chroma), nil, true, false)
            }
            if canReuseIdentitySource(frame.pixelBuffer) {
                guard let mapped = try? planes(frame.pixelBuffer, size: low) else { return nil }
                retained.append(mapped)
                return (frame.pixelBuffer, nil, (mapped.luma, mapped.chroma), nil, true, false)
            }
            guard canBatchGPUPrimaryLow,
                let source = try? reference(frame), let chroma = source.chroma,
                let pool = try? resolveSourcePool(),
                let output = try? pool.makeMutable()
            else { return nil }
            var mappedViews: (CVMetalTexture, CVMetalTexture, any MTLTexture, any MTLTexture)?
            output.withUnsafeBuffer { dest in
                PixelConverter.attach709(to: dest)
                if let yView = try? texture(
                    dest, format: .r8Unorm, size: low, usage: [.shaderRead, .shaderWrite]),
                    let cView = try? texture(
                        dest, format: .rg8Unorm, size: lowHalf, plane: 1, usage: [.shaderRead, .shaderWrite]),
                    let yTex = CVMetalTextureGetTexture(yView),
                    let cTex = CVMetalTextureGetTexture(cView)
                {
                    mappedViews = (yView, cView, yTex, cTex)
                }
            }
            guard let mappedViews else { return nil }
            let boxed = ExclusiveMutableBuffer(output)
            retained.append(source)
            retained.append(boxed)
            retained.append(mappedViews.0)
            retained.append(mappedViews.1)
            return (nil, boxed, (mappedViews.2, mappedViews.3), (source, chroma), false, true)
        }

        guard let lowP = resolveLow(previous, existing: existingPreviousLow),
            let lowC = resolveLow(current, existing: existingCurrentLow)
        else { return nil }
        let readyLowPrev = lowP.ready
        let mutLowPrev = lowP.mutable
        let lowPrevTex = lowP.tex
        let lowPrevSource = lowP.gpuSrc
        let readyLowCurr = lowC.ready
        let mutLowCurr = lowC.mutable
        let lowCurrTex = lowC.tex
        let lowCurrSource = lowC.gpuSrc

        // 2. Resolve fastLow720 buffers (either cached or queued for GPU shrink from low1080).
        func resolveFast(_ frame: VideoFrame) -> (
            ready: CVReadOnlyPixelBuffer?, mutable: ExclusiveMutableBuffer?,
            tex: (luma: any MTLTexture, chroma: any MTLTexture), needsShrink: Bool
        )? {
            if let hit = cachedFastLow.first(where: { $0.source === frame.pixelBuffer }) {
                guard let mapped = try? planes(hit.low, size: fastTarget) else { return nil }
                retained.append(mapped)
                return (hit.low, nil, (mapped.luma, mapped.chroma), false)
            }
            guard let output = try? fastSourcePool.makeMutable() else { return nil }
            var mappedViews: (CVMetalTexture, CVMetalTexture, any MTLTexture, any MTLTexture)?
            output.withUnsafeBuffer { dest in
                PixelConverter.attach709(to: dest)
                if let yView = try? texture(
                    dest, format: .r8Unorm, size: fastTarget, usage: [.shaderRead, .shaderWrite]),
                    let cView = try? texture(
                        dest, format: .rg8Unorm, size: fastHalf, plane: 1, usage: [.shaderRead, .shaderWrite]),
                    let yTex = CVMetalTextureGetTexture(yView),
                    let cTex = CVMetalTextureGetTexture(cView)
                {
                    mappedViews = (yView, cView, yTex, cTex)
                }
            }
            guard let mappedViews else { return nil }
            let boxed = ExclusiveMutableBuffer(output)
            retained.append(boxed)
            retained.append(mappedViews.0)
            retained.append(mappedViews.1)
            return (nil, boxed, (mappedViews.2, mappedViews.3), true)
        }

        guard let fastP = resolveFast(previous), let fastC = resolveFast(current) else { return nil }
        let readyFastPrev = fastP.ready
        let mutFastPrev = fastP.mutable
        let fastPrevTex = fastP.tex
        let needsFastPrevShrink = fastP.needsShrink
        let readyFastCurr = fastC.ready
        let mutFastCurr = fastC.mutable
        let fastCurrTex = fastC.tex
        let needsFastCurrShrink = fastC.needsShrink

        // 3. Determine whether Pre-VT HUD inpainting runs on this 720p pair.
        let activeMinAge = hudPersistMinAgeOverride ?? Self.hudPersistMinAge
        var mutCleanPrev: ExclusiveMutableBuffer?
        var mutCleanCurr: ExclusiveMutableBuffer?
        var cleanTex: (ay: any MTLTexture, ac: any MTLTexture, by: any MTLTexture, bc: any MTLTexture)?
        var activePyramid: HUDInpaintPyramid?
        var activePersistTex: (any MTLTexture)?
        let wantsInpaint =
            (preVTHUDInpaintOverride ?? Self.preVTHUDInpaintEnabled)
            && hudPersistMovingFrames >= Int(activeMinAge)
            && !hudPersistNeedsClear
            && hudPersistTextures.count == 2
        if wantsInpaint,
            let cleanPool = resolveCleanSourcePool(for: fastTarget),
            let pyramid = resolveHUDInpaintPyramid(for: fastTarget),
            let outA = try? cleanPool.makeMutable(),
            let outB = try? cleanPool.makeMutable()
        {
            var mappedClean:
                (
                    CVMetalTexture, CVMetalTexture, CVMetalTexture, CVMetalTexture,
                    any MTLTexture, any MTLTexture, any MTLTexture, any MTLTexture
                )?
            outA.withUnsafeBuffer { destA in
                outB.withUnsafeBuffer { destB in
                    PixelConverter.attach709(to: destA)
                    PixelConverter.attach709(to: destB)
                    if let cAYView = try? texture(destA, format: .r8Unorm, size: fastTarget, usage: .shaderWrite),
                        let cACView = try? texture(
                            destA, format: .rg8Unorm, size: fastHalf, plane: 1, usage: .shaderWrite),
                        let cBYView = try? texture(destB, format: .r8Unorm, size: fastTarget, usage: .shaderWrite),
                        let cBCView = try? texture(
                            destB, format: .rg8Unorm, size: fastHalf, plane: 1, usage: .shaderWrite),
                        let cAY = CVMetalTextureGetTexture(cAYView),
                        let cAC = CVMetalTextureGetTexture(cACView),
                        let cBY = CVMetalTextureGetTexture(cBYView),
                        let cBC = CVMetalTextureGetTexture(cBCView)
                    {
                        mappedClean = (cAYView, cACView, cBYView, cBCView, cAY, cAC, cBY, cBC)
                    }
                }
            }
            if let mappedClean {
                let boxedA = ExclusiveMutableBuffer(outA)
                let boxedB = ExclusiveMutableBuffer(outB)
                retained.append(boxedA)
                retained.append(boxedB)
                retained.append(mappedClean.0)
                retained.append(mappedClean.1)
                retained.append(mappedClean.2)
                retained.append(mappedClean.3)
                cleanTex = (mappedClean.4, mappedClean.5, mappedClean.6, mappedClean.7)
                mutCleanPrev = boxedA
                mutCleanCurr = boxedB
                activePyramid = pyramid
                activePersistTex = hudPersistTextures[hudPersistReadIndex]
            }
        }

        // 4. Encode all required stages into ONE serial MTLCommandBuffer + ONE waitUntilCompleted().
        let didPrimaryLow = lowPrevSource != nil || lowCurrSource != nil
        let didFastLow = needsFastPrevShrink || needsFastCurrShrink
        let didInpaint = cleanTex != nil && activePyramid != nil && activePersistTex != nil
        var commandBufferCount = 0
        if didPrimaryLow || didFastLow || didInpaint {
            guard let command = queue.makeCommandBuffer(),
                let encoder = command.makeComputeCommandEncoder()
            else { return nil }
            if let lowPrevSource {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowPrevSource.source.image, index: 0)
                encoder.setTexture(lowPrevTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowPrevSource.chroma, index: 0)
                encoder.setTexture(lowPrevTex.chroma, index: 1)
                var offset = lowPrevSource.source.offset
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: lowHalf.width, height: lowHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if let lowCurrSource {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowCurrSource.source.image, index: 0)
                encoder.setTexture(lowCurrTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowCurrSource.chroma, index: 0)
                encoder.setTexture(lowCurrTex.chroma, index: 1)
                var offset = lowCurrSource.source.offset
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: lowHalf.width, height: lowHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            var zeroOffset = SIMD2<Float>.zero
            if needsFastPrevShrink {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowPrevTex.luma, index: 0)
                encoder.setTexture(fastPrevTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: fastTarget.width, height: fastTarget.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowPrevTex.chroma, index: 0)
                encoder.setTexture(fastPrevTex.chroma, index: 1)
                encoder.setBytes(&zeroOffset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: fastHalf.width, height: fastHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if needsFastCurrShrink {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowCurrTex.luma, index: 0)
                encoder.setTexture(fastCurrTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: fastTarget.width, height: fastTarget.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowCurrTex.chroma, index: 0)
                encoder.setTexture(fastCurrTex.chroma, index: 1)
                encoder.setBytes(&zeroOffset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: fastHalf.width, height: fastHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if let cleanTex, let activePyramid, let activePersistTex {
                let useLow1080Ref = activePersistTex.width > fastTarget.width
                let refA = useLow1080Ref ? lowPrevTex : fastPrevTex
                let refB = useLow1080Ref ? lowCurrTex : fastCurrTex
                encodeHUDInpaintPair(
                    into: encoder, persistTex: activePersistTex,
                    lowALuma: fastPrevTex.luma, lowAChroma: fastPrevTex.chroma,
                    lowBLuma: fastCurrTex.luma, lowBChroma: fastCurrTex.chroma,
                    refALuma: refA.luma, refAChroma: refA.chroma,
                    refBLuma: refB.luma, refBChroma: refB.chroma,
                    target: fastTarget, pyramid: activePyramid,
                    minAge: activeMinAge, dilateRadius: 2,
                    outAY: cleanTex.ay, outAC: cleanTex.ac,
                    outBY: cleanTex.by, outBC: cleanTex.bc)
            }
            encoder.endEncoding()
            let waitStarted = mediaHostTime()
            withExtendedLifetime(retained) {
                command.commit()
                command.waitUntilCompleted()
            }
            let waitDuration = max(0, mediaHostTime() - waitStarted)
            let execDuration = command.gpuEndTime > command.gpuStartTime ? command.gpuEndTime - command.gpuStartTime : 0
            // Attribute the single combined GPU wait/exec to the final batched stage so preVT_sum never double-counts.
            if didInpaint {
                pendingInpaintGPUWait += waitDuration
                pendingInpaintGPUExecution += execDuration
            } else if didFastLow {
                pendingFastLowGPUWait += waitDuration
                pendingFastLowGPUExecution += execDuration
            } else {
                pendingLowGPUWait += waitDuration
                pendingLowGPUExecution += execDuration
            }
            flushTextureCacheIfDue()
            guard command.status == .completed else { return nil }
            commandBufferCount = 1
        }

        // 5. Publish outputs & caches atomically ONLY after GPU completion.
        if lowP.cacheHit { pendingLowCacheHits += 1 }
        if lowP.cacheMiss { pendingLowCacheMisses += 1 }
        if lowC.cacheHit { pendingLowCacheHits += 1 }
        if lowC.cacheMiss { pendingLowCacheMisses += 1 }
        let finalLowPrev: CVReadOnlyPixelBuffer
        if let mut = mutLowPrev?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            cachedLow = Array((cachedLow + [(previous.pixelBuffer, ro)]).suffix(2))
            finalLowPrev = ro
        } else if let readyLowPrev {
            if existingPreviousLow == nil && !cachedLow.contains(where: { $0.source === previous.pixelBuffer }) {
                cachedLow = Array((cachedLow + [(previous.pixelBuffer, readyLowPrev)]).suffix(2))
            }
            finalLowPrev = readyLowPrev
        } else {
            return nil
        }

        let finalLowCurr: CVReadOnlyPixelBuffer
        if let mut = mutLowCurr?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            cachedLow = Array((cachedLow + [(current.pixelBuffer, ro)]).suffix(2))
            finalLowCurr = ro
        } else if let readyLowCurr {
            if existingCurrentLow == nil && !cachedLow.contains(where: { $0.source === current.pixelBuffer }) {
                cachedLow = Array((cachedLow + [(current.pixelBuffer, readyLowCurr)]).suffix(2))
            }
            finalLowCurr = readyLowCurr
        } else {
            return nil
        }

        let finalFastPrev: CVReadOnlyPixelBuffer
        if let mut = mutFastPrev?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            cachedFastLow = Array((cachedFastLow + [(previous.pixelBuffer, ro)]).suffix(2))
            finalFastPrev = ro
        } else if let readyFastPrev {
            finalFastPrev = readyFastPrev
        } else {
            return nil
        }

        let finalFastCurr: CVReadOnlyPixelBuffer
        if let mut = mutFastCurr?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            cachedFastLow = Array((cachedFastLow + [(current.pixelBuffer, ro)]).suffix(2))
            finalFastCurr = ro
        } else if let readyFastCurr {
            finalFastCurr = readyFastCurr
        } else {
            return nil
        }

        let vtPrev: CVReadOnlyPixelBuffer
        let vtCurr: CVReadOnlyPixelBuffer
        let inpaintApplied: Bool
        if let cleanA = mutCleanPrev?.take(), let cleanB = mutCleanCurr?.take(), let activePyramid {
            let roA = CVReadOnlyPixelBuffer(cleanA)
            let roB = CVReadOnlyPixelBuffer(cleanB)
            let pairIDs = (ObjectIdentifier(finalLowPrev), ObjectIdentifier(finalLowCurr))
            lastPreVTCleanPair = ActivePreVTCleanPair(
                pairIDs: pairIDs, previous: roA, current: roB,
                dilatedMask: activePyramid.maskDil, size: fastTarget)
            vtPrev = roA
            vtCurr = roB
            inpaintApplied = true
        } else {
            vtPrev = finalFastPrev
            vtCurr = finalFastCurr
            inpaintApplied = false
        }

        return BatchedFastLowPairResult(
            previousLow1080: finalLowPrev, currentLow1080: finalLowCurr,
            fastPrevious: finalFastPrev, fastCurrent: finalFastCurr,
            vtPrevious: vtPrev, vtCurrent: vtCurr,
            preVTHUDInpaintApplied: inpaintApplied, commandBufferCount: commandBufferCount)
    }

    /// Removes multi-frame persistent opaque and semi-transparent HUD overlays from `720p` or `1056p`
    /// panning VT inputs using Canny-hysteresis Dekel persistent gradients and a 7-level premultiplied
    /// Metal Pull-Push pyramid (Burt & Adelson 1983 / Kraus & Strengert 2007 / Dekel et al. CVPR 2017)
    /// so Apple VT interpolates unobstructed world motion before native 4K HUD + Porter-Duff compositing.
    func inpaintLowPair(
        previousLow: CVReadOnlyPixelBuffer, currentLow: CVReadOnlyPixelBuffer, size target: VideoSize,
        selectPairIDs: (ObjectIdentifier, ObjectIdentifier)? = nil,
        persistReferencePrevious: CVReadOnlyPixelBuffer? = nil,
        persistReferenceCurrent: CVReadOnlyPixelBuffer? = nil
    ) -> (previous: CVReadOnlyPixelBuffer, current: CVReadOnlyPixelBuffer)? {
        let activeMinAge = hudPersistMinAgeOverride ?? Self.hudPersistMinAge
        guard preVTHUDInpaintOverride ?? Self.preVTHUDInpaintEnabled,
            hudPersistMovingFrames >= Int(activeMinAge),
            !hudPersistNeedsClear,
            hudPersistTextures.count == 2,
            let cleanPool = resolveCleanSourcePool(for: target),
            let pyramid = resolveHUDInpaintPyramid(for: target)
        else { return nil }
        let half = VideoSize(width: target.width / 2, height: target.height / 2)
        guard let lowA = try? planes(previousLow, size: target),
            let lowB = try? planes(currentLow, size: target),
            let outA = try? cleanPool.makeMutable(),
            let outB = try? cleanPool.makeMutable()
        else { return nil }
        let persistTex = hudPersistTextures[hudPersistReadIndex]
        let persistSize = VideoSize(width: persistTex.width, height: persistTex.height)
        let refPlanesA: Planes?
        let refPlanesB: Planes?
        if let refPrev = persistReferencePrevious, let refCurr = persistReferenceCurrent,
            persistSize.width > target.width,
            let mappedA = try? planes(refPrev, size: persistSize),
            let mappedB = try? planes(refCurr, size: persistSize)
        {
            refPlanesA = mappedA
            refPlanesB = mappedB
        } else {
            refPlanesA = nil
            refPlanesB = nil
        }
        let dilateRadius: Int32 = target.width <= Self.adaptiveFlowScaleSize.width ? 2 : 3
        var succeeded = false
        outA.withUnsafeBuffer { destA in
            outB.withUnsafeBuffer { destB in
                PixelConverter.attach709(to: destA)
                PixelConverter.attach709(to: destB)
                guard let cAYView = try? texture(destA, format: .r8Unorm, size: target, usage: .shaderWrite),
                    let cACView = try? texture(destA, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite),
                    let cBYView = try? texture(destB, format: .r8Unorm, size: target, usage: .shaderWrite),
                    let cBCView = try? texture(destB, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite),
                    let cAY = CVMetalTextureGetTexture(cAYView),
                    let cAC = CVMetalTextureGetTexture(cACView),
                    let cBY = CVMetalTextureGetTexture(cBYView),
                    let cBC = CVMetalTextureGetTexture(cBCView),
                    let command = queue.makeCommandBuffer(),
                    let encoder = command.makeComputeCommandEncoder()
                else { return }
                let maskRefA = refPlanesA ?? lowA
                let maskRefB = refPlanesB ?? lowB
                encodeHUDInpaintPair(
                    into: encoder, persistTex: persistTex,
                    lowALuma: lowA.luma, lowAChroma: lowA.chroma,
                    lowBLuma: lowB.luma, lowBChroma: lowB.chroma,
                    refALuma: maskRefA.luma, refAChroma: maskRefA.chroma,
                    refBLuma: maskRefB.luma, refBChroma: maskRefB.chroma,
                    target: target, pyramid: pyramid,
                    minAge: activeMinAge, dilateRadius: dilateRadius,
                    outAY: cAY, outAC: cAC, outBY: cBY, outBC: cBC)
                encoder.endEncoding()
                let waitStarted = mediaHostTime()
                withExtendedLifetime((lowA, lowB, refPlanesA, refPlanesB, cAYView, cACView, cBYView, cBCView)) {
                    command.commit()
                    command.waitUntilCompleted()
                }
                pendingInpaintGPUWait += max(0, mediaHostTime() - waitStarted)
                if command.gpuEndTime > command.gpuStartTime {
                    pendingInpaintGPUExecution += command.gpuEndTime - command.gpuStartTime
                }
                succeeded = command.status == .completed
            }
        }
        guard succeeded else { return nil }
        let readOnlyA = CVReadOnlyPixelBuffer(outA)
        let readOnlyB = CVReadOnlyPixelBuffer(outB)
        if let pairIDs = selectPairIDs {
            lastPreVTCleanPair = ActivePreVTCleanPair(
                pairIDs: pairIDs, previous: readOnlyA, current: readOnlyB,
                dilatedMask: pyramid.maskDil, size: target)
        }
        return (readOnlyA, readOnlyB)
    }

    func inpaintFastLowPair(
        previousLow: CVReadOnlyPixelBuffer, currentLow: CVReadOnlyPixelBuffer,
        selectPairIDs: (ObjectIdentifier, ObjectIdentifier)? = nil,
        persistReferencePrevious: CVReadOnlyPixelBuffer? = nil,
        persistReferenceCurrent: CVReadOnlyPixelBuffer? = nil
    ) -> (previous: CVReadOnlyPixelBuffer, current: CVReadOnlyPixelBuffer)? {
        inpaintLowPair(
            previousLow: previousLow, currentLow: currentLow,
            size: Self.adaptiveFlowScaleSize, selectPairIDs: selectPairIDs,
            persistReferencePrevious: persistReferencePrevious,
            persistReferenceCurrent: persistReferenceCurrent)
    }

    /// Downscales 4K NV12 to 1080p on CPU SIMD for L2 (720p ANE VT + 1080p media-engine motion).
    private func motionLowFrame(_ frame: VideoFrame) throws -> CVReadOnlyPixelBuffer? {
        guard let motionSourcePool else { return nil }
        if let hit = cachedMotionLow.first(where: { $0.source === frame.pixelBuffer }) { return hit.low }
        let output = try motionSourcePool.makeMutable()
        guard
            Self.shrinkNV12HalfOnCPU(
                from: frame.pixelBuffer, sourceSize: input, to: output, targetSize: motionSize,
                fused: usesFusedCPUShrink)
        else {
            return nil
        }
        let low = CVReadOnlyPixelBuffer(output)
        cachedMotionLow = Array((cachedMotionLow + [(frame.pixelBuffer, low)]).suffix(2))
        return low
    }

    /// Downscales the 1080p/720p motion reference 2:1 on CPU SIMD (~0.06 ms) for lightweight asymmetric
    /// forward occlusion estimation (~0.89 ms on the media engine at 960×540).
    private func forwardLowFrame(from motionRef: CVReadOnlyPixelBuffer, key: CVReadOnlyPixelBuffer) throws
        -> CVReadOnlyPixelBuffer?
    {
        guard let forwardSourcePool else { return motionRef }
        if let hit = cachedForwardLow.lookup(key) { return hit }
        let output = try forwardSourcePool.makeMutable()
        let shrinkStarted = mediaHostTime()
        guard
            Self.shrinkNV12HalfOnCPU(
                from: motionRef, sourceSize: motionSize, to: output, targetSize: forwardMotionSize,
                fused: usesFusedCPUShrink)
        else { return nil }
        pendingForwardShrinkCPU += max(0, mediaHostTime() - shrinkStarted)
        let low = CVReadOnlyPixelBuffer(output)
        cachedForwardLow.insert(key: key, value: low)
        return low
    }

    private func canReuseIdentitySource(_ buffer: CVReadOnlyPixelBuffer) -> Bool {
        guard input == low else { return false }
        let alignment = max(1, requiredSourceRowAlignment)
        return buffer.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetIOSurface(pixel) != nil,
                CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                CVPixelBufferGetPlaneCount(pixel) == 2,
                CVPixelBufferGetWidth(pixel) == low.width,
                CVPixelBufferGetHeight(pixel) == low.height,
                CVPixelBufferGetWidthOfPlane(pixel, 0) == low.width,
                CVPixelBufferGetHeightOfPlane(pixel, 0) == low.height,
                CVPixelBufferGetWidthOfPlane(pixel, 1) == low.width / 2,
                CVPixelBufferGetHeightOfPlane(pixel, 1) == low.height / 2
            else { return false }
            return CVPixelBufferGetBytesPerRowOfPlane(pixel, 0).isMultiple(of: alignment)
                && CVPixelBufferGetBytesPerRowOfPlane(pixel, 1).isMultiple(of: alignment)
        }
    }

    /// Drains per-pair low-resolution reference preparation breakdown (cache hits/misses, blocking GPU
    /// `waitUntilCompleted()` time, actual GPU kernel execution time, and CPU shrink / pre-switch durations).
    func drainLowFramePreparation(preSwitchCPU: Double = 0) -> HybridDownscaleTiming {
        let timing = HybridDownscaleTiming(
            cacheHits: pendingLowCacheHits,
            cacheMisses: pendingLowCacheMisses,
            gpuWait: pendingLowGPUWait,
            gpuExecution: pendingLowGPUExecution,
            cpuDuration: pendingLowCPUDuration,
            fastLowGPUWait: pendingFastLowGPUWait,
            fastLowGPUExecution: pendingFastLowGPUExecution,
            preSwitchCPU: preSwitchCPU,
            inpaintGPUWait: pendingInpaintGPUWait,
            inpaintGPUExecution: pendingInpaintGPUExecution,
            forwardShrinkCPU: pendingForwardShrinkCPU)
        pendingLowCacheHits = 0
        pendingLowCacheMisses = 0
        pendingLowGPUWait = 0
        pendingLowGPUExecution = 0
        pendingLowCPUDuration = 0
        pendingFastLowGPUWait = 0
        pendingFastLowGPUExecution = 0
        pendingInpaintGPUWait = 0
        pendingInpaintGPUExecution = 0
        pendingForwardShrinkCPU = 0
        return timing
    }

    /// The downscaled copy handed to VT, reused for the next pair. Identity 420v inputs (`low == input`)
    /// pass through zero-copy when alignment matches; exact 2:1 NV12 inputs shrink on the CPU in one pass;
    /// other NV12 sizes use Metal, and non-NV12 formats use VideoToolbox.
    func lowFrame(_ frame: VideoFrame) throws -> CVReadOnlyPixelBuffer {
        if let hit = cachedLow.first(where: { $0.source === frame.pixelBuffer }) {
            pendingLowCacheHits += 1
            return hit.low
        }
        if canReuseIdentitySource(frame.pixelBuffer) {
            pendingLowCacheHits += 1
            let low = frame.pixelBuffer
            cachedLow = Array((cachedLow + [(frame.pixelBuffer, low)]).suffix(2))
            return low
        }
        pendingLowCacheMisses += 1
        let output = try resolveSourcePool().makeMutable()
        if usesCPUDownscale && input.width == low.width * 2 && input.height == low.height * 2 {
            let cpuStarted = mediaHostTime()
            if Self.shrinkNV12HalfOnCPU(
                from: frame.pixelBuffer, sourceSize: input, to: output, targetSize: low,
                fused: usesFusedCPUShrink)
            {
                pendingLowCPUDuration += max(0, mediaHostTime() - cpuStarted)
                let low = CVReadOnlyPixelBuffer(output)
                cachedLow = Array((cachedLow + [(frame.pixelBuffer, low)]).suffix(2))
                return low
            }
        }
        // In L2 mode (720p VT + 1080p ME on 4K), shrink from the CPU-cached 1080p surface (3.1 MB)
        // instead of reading the full 4K frame (12.4 MB) again on GPU.
        if let motionLow = try? motionLowFrame(frame), let motionPlanes = try? planes(motionLow, size: motionSize) {
            try output.withUnsafeBuffer { destination in
                PixelConverter.attach709(to: destination)
                let luma = try texture(destination, format: .r8Unorm, size: low, usage: .shaderWrite)
                let half = VideoSize(width: low.width / 2, height: low.height / 2)
                let lowChroma = try texture(destination, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
                guard let command = queue.makeCommandBuffer(),
                    let encoder = command.makeComputeCommandEncoder(
                        dispatchType: Self.concurrentShrinkEncoderEnabled ? .concurrent : .serial),
                    let lumaTexture = CVMetalTextureGetTexture(luma),
                    let chromaTexture = CVMetalTextureGetTexture(lowChroma)
                else {
                    throw PipelineError(AppText("无法编码混合插帧缩图", "Could not encode hybrid interpolation downscaling."))
                }
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(motionPlanes.luma, index: 0)
                encoder.setTexture(lumaTexture, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(motionPlanes.chroma, index: 0)
                encoder.setTexture(chromaTexture, index: 1)
                var offset = SIMD2<Float>.zero
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: half.width, height: half.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                encoder.endEncoding()
                let waitStarted = mediaHostTime()
                withExtendedLifetime((motionPlanes, luma, lowChroma)) {
                    command.commit()
                    command.waitUntilCompleted()
                }
                pendingLowGPUWait += max(0, mediaHostTime() - waitStarted)
                if command.gpuEndTime > command.gpuStartTime {
                    pendingLowGPUExecution += command.gpuEndTime - command.gpuStartTime
                }
                flushTextureCacheIfDue()
                if let error = command.error { throw error }
                guard command.status == .completed else {
                    throw PipelineError(AppText("混合插帧缩图没有完成", "Hybrid interpolation downscaling did not complete."))
                }
            }
            let low = CVReadOnlyPixelBuffer(output)
            cachedLow = Array((cachedLow + [(frame.pixelBuffer, low)]).suffix(2))
            return low
        }
        if input != low, let source = try reference(frame), let chroma = source.chroma {
            try output.withUnsafeBuffer { destination in
                PixelConverter.attach709(to: destination)
                let luma = try texture(destination, format: .r8Unorm, size: low, usage: .shaderWrite)
                let half = VideoSize(width: low.width / 2, height: low.height / 2)
                let lowChroma = try texture(destination, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
                guard let command = queue.makeCommandBuffer(),
                    let encoder = command.makeComputeCommandEncoder(
                        dispatchType: Self.concurrentShrinkEncoderEnabled ? .concurrent : .serial),
                    let lumaTexture = CVMetalTextureGetTexture(luma),
                    let chromaTexture = CVMetalTextureGetTexture(lowChroma)
                else {
                    throw PipelineError(AppText("无法编码混合插帧缩图", "Could not encode hybrid interpolation downscaling."))
                }
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(source.image, index: 0)
                encoder.setTexture(lumaTexture, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(chroma, index: 0)
                encoder.setTexture(chromaTexture, index: 1)
                var offset = source.offset
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: half.width, height: half.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                encoder.endEncoding()
                let waitStarted = mediaHostTime()
                withExtendedLifetime((source, luma, lowChroma)) {
                    command.commit()
                    command.waitUntilCompleted()
                }
                pendingLowGPUWait += max(0, mediaHostTime() - waitStarted)
                if command.gpuEndTime > command.gpuStartTime {
                    pendingLowGPUExecution += command.gpuEndTime - command.gpuStartTime
                }
                flushTextureCacheIfDue()
                if let error = command.error { throw error }
                guard command.status == .completed else {
                    throw PipelineError(AppText("混合插帧缩图没有完成", "Hybrid interpolation downscaling did not complete."))
                }
            }
        } else {
            let transferStarted = mediaHostTime()
            var status = noErr
            frame.pixelBuffer.withUnsafeBuffer { source in
                output.withUnsafeBuffer { destination in
                    if PixelConverter.isHDR10PQ(source) {
                        PixelConverter.attachHDR10PQ(to: destination)
                    } else {
                        PixelConverter.attach709(to: destination)
                    }
                    status = VTPixelTransferSessionTransferImage(transfer, from: source, to: destination)
                }
            }
            pendingLowCPUDuration += max(0, mediaHostTime() - transferStarted)
            guard status == noErr else {
                throw PipelineError(AppText("混合插帧缩图失败：\(status)", "Hybrid interpolation downscaling failed: \(status)"))
            }
        }
        let low = CVReadOnlyPixelBuffer(output)
        cachedLow = Array((cachedLow + [(frame.pixelBuffer, low)]).suffix(2))
        return low
    }

    /// Downscales the cached 1080p NV12 reference (3.1 MB) to 720p (~0.18 ms on Metal) for Adaptive Flow Scale
    /// during fast camera pans, reusing per-frame cache entries across consecutive pairs.
    func fastLowFrame(_ frame: VideoFrame, from low1080: CVReadOnlyPixelBuffer) throws -> CVReadOnlyPixelBuffer {
        guard let fastSourcePool else { return low1080 }
        if let hit = cachedFastLow.first(where: { $0.source === frame.pixelBuffer }) { return hit.low }
        let target = Self.adaptiveFlowScaleSize
        let lowPlanes = try planes(low1080, size: low)
        let output = try fastSourcePool.makeMutable()
        try output.withUnsafeBuffer { destination in
            PixelConverter.attach709(to: destination)
            let luma = try texture(destination, format: .r8Unorm, size: target, usage: .shaderWrite)
            let half = VideoSize(width: target.width / 2, height: target.height / 2)
            let lowChroma = try texture(destination, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
            guard let command = queue.makeCommandBuffer(),
                let encoder = command.makeComputeCommandEncoder(
                    dispatchType: Self.concurrentShrinkEncoderEnabled ? .concurrent : .serial),
                let lumaTexture = CVMetalTextureGetTexture(luma),
                let chromaTexture = CVMetalTextureGetTexture(lowChroma)
            else {
                throw PipelineError(AppText("无法编码自适应流尺度缩图", "Could not encode adaptive flow-scale downscaling."))
            }
            encoder.setComputePipelineState(shrinkLuma)
            encoder.setTexture(lowPlanes.luma, index: 0)
            encoder.setTexture(lumaTexture, index: 1)
            encoder.dispatchThreads(
                MTLSize(width: target.width, height: target.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            encoder.setComputePipelineState(shrinkChroma)
            encoder.setTexture(lowPlanes.chroma, index: 0)
            encoder.setTexture(chromaTexture, index: 1)
            var offset = SIMD2<Float>.zero
            encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: half.width, height: half.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            encoder.endEncoding()
            let waitStarted = mediaHostTime()
            withExtendedLifetime((lowPlanes, luma, lowChroma)) {
                command.commit()
                command.waitUntilCompleted()
            }
            pendingFastLowGPUWait += max(0, mediaHostTime() - waitStarted)
            if command.gpuEndTime > command.gpuStartTime {
                pendingFastLowGPUExecution += command.gpuEndTime - command.gpuStartTime
            }
            flushTextureCacheIfDue()
            if let error = command.error { throw error }
            guard command.status == .completed else {
                throw PipelineError(
                    AppText("自适应流尺度缩图没有完成", "Adaptive flow-scale downscaling did not complete."))
            }
        }
        let fastLow = CVReadOnlyPixelBuffer(output)
        cachedFastLow = Array((cachedFastLow + [(frame.pixelBuffer, fastLow)]).suffix(2))
        return fastLow
    }

    func fastDestination(at time: CMTime, hdr10PQ: Bool = false) throws -> VTFrameProcessorFrame {
        guard let fastDestinationPool else {
            throw PipelineError(AppText("自适应流尺度输出池未建立", "The adaptive flow-scale destination pool is unavailable."))
        }
        return try fastDestinationPool.makeVTFrame(at: time, hdr10PQ: hdr10PQ)
    }

    func destination(
        at time: CMTime, hdr10PQ: Bool = false, copyChromaLocationFrom reference: CVReadOnlyPixelBuffer? = nil
    ) throws -> VTFrameProcessorFrame {
        let frame = try destinationPool.makeVTFrame(at: time, hdr10PQ: hdr10PQ)
        if input == low, let reference {
            reference.withUnsafeBuffer { source in
                PixelConverter.copyChromaLocation(from: source, to: frame.buffer)
            }
        }
        return frame
    }

    private final class ExclusiveMutableBuffer: @unchecked Sendable {
        var buffer: CVMutablePixelBuffer?
        init(_ buffer: consuming CVMutablePixelBuffer) { self.buffer = consume buffer }
        func take() -> CVMutablePixelBuffer? { buffer.take() }
    }

    /// Starts hardware motion estimation on the media engine so it can run concurrently with VT.
    /// Progressively exposes `B → A` (backward) as soon as ready and then `A → B` (forward when enabled;
    /// ~4.6 ms total at 1080p, hidden inside the ~12 ms VT pass). Skips non-420v inputs gracefully.
    func startMotionEstimation(previous: VideoFrame, current: VideoFrame) -> MotionEstimationHandle? {
        guard let motionSession else { return nil }
        func isNative420v(_ buffer: CVReadOnlyPixelBuffer) -> Bool {
            buffer.withUnsafeBuffer { pixel in
                CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                    && CVPixelBufferGetWidth(pixel) == input.width
                    && CVPixelBufferGetHeight(pixel) == input.height
            }
        }
        guard isNative420v(previous.pixelBuffer), isNative420v(current.pixelBuffer) else { return nil }
        let refA: CVReadOnlyPixelBuffer
        let refB: CVReadOnlyPixelBuffer
        if motionSize == low {
            guard
                let lowA = cachedLow.first(where: { $0.source === previous.pixelBuffer })?.low
                    ?? (try? lowFrame(previous)),
                let lowB = cachedLow.first(where: { $0.source === current.pixelBuffer })?.low
                    ?? (try? lowFrame(current))
            else { return nil }
            refA = lowA
            refB = lowB
        } else if motionSourcePool != nil {
            guard
                let lowA = cachedMotionLow.first(where: { $0.source === previous.pixelBuffer })?.low
                    ?? (try? motionLowFrame(previous)),
                let lowB = cachedMotionLow.first(where: { $0.source === current.pixelBuffer })?.low
                    ?? (try? motionLowFrame(current))
            else { return nil }
            refA = lowA
            refB = lowB
        } else {
            refA = previous.pixelBuffer
            refB = current.pixelBuffer
        }
        let forwardSession = forwardMotionSession
        let asyncForwardShrink = usesFusedCPUShrink && forwardSession != nil && forwardSourcePool != nil
        var fwdRefA: CVReadOnlyPixelBuffer?
        var fwdRefB: CVReadOnlyPixelBuffer?
        var pendingOutA: ExclusiveMutableBuffer?
        var pendingOutB: ExclusiveMutableBuffer?
        if asyncForwardShrink, let forwardSourcePool {
            fwdRefA = cachedForwardLow.lookup(previous.pixelBuffer)
            fwdRefB = cachedForwardLow.lookup(current.pixelBuffer)
            if fwdRefA == nil, let mutable = try? forwardSourcePool.makeMutable() {
                pendingOutA = ExclusiveMutableBuffer(mutable)
            }
            if fwdRefB == nil, let mutable = try? forwardSourcePool.makeMutable() {
                pendingOutB = ExclusiveMutableBuffer(mutable)
            }
        } else if forwardSession != nil {
            fwdRefA = try? forwardLowFrame(from: refA, key: previous.pixelBuffer)
            fwdRefB = try? forwardLowFrame(from: refB, key: current.pixelBuffer)
        }
        let priorHandle = activeMotionHandle.flatMap { $0.isFinished ? nil : $0 }
        let refAID = refA.withUnsafeBuffer { ObjectIdentifier($0) }
        let refBID = refB.withUnsafeBuffer { ObjectIdentifier($0) }
        let useNextRefHint = meNextRefHintOverride ?? Self.meNextRefHintEnabled
        let continuousReference = priorHandle == nil && lastMotionCurrentBufferID == refAID
        lastMotionCurrentBufferID = refBID
        let passNextRefHint = useNextRefHint ? true : continuousReference
        lastMotionUsedReferenceHint = passNextRefHint
        let backwardFlags: VTMotionEstimationSession.FrameFlags =
            passNextRefHint ? .currentBufferWillBeNextReferenceBuffer : []
        let capturedEpochBox = motionEpochBox
        let capturedEpoch = motionEpochBox.current()
        motionPairCounter &+= 1
        let pairID = motionPairCounter
        let capturedMotionSize = motionSize
        let capturedForwardSize = forwardMotionSize
        let capturedPrevKey = previous.pixelBuffer
        let capturedCurrKey = current.pixelBuffer
        let capturedFused = usesFusedCPUShrink
        let capturedForwardCache = cachedForwardLow
        let initialFwdA = fwdRefA
        let initialFwdB = fwdRefB
        let outA = pendingOutA
        let outB = pendingOutB
        let handle = MotionEstimationHandle(sessionEpoch: capturedEpoch, pairID: pairID) { handle in
            if let priorHandle {
                _ = await priorHandle.value
            }
            guard capturedEpochBox.current() == capturedEpoch else { return }
            let startedAt = mediaHostTime()
            guard
                let backward = try? await motionSession.motion(
                    of: refB, comparedTo: refA, flags: backwardFlags
                ).motionVector
            else { return }
            let backwardFinishedAt = mediaHostTime()
            guard capturedEpochBox.current() == capturedEpoch else { return }
            handle.recordBackward(backward, startedAt: startedAt, finishedAt: backwardFinishedAt)
            if let forwardSession {
                var resolvedA = initialFwdA
                var resolvedB = initialFwdB
                if resolvedA == nil, let mutable = outA?.take(),
                    Self.shrinkNV12HalfOnCPU(
                        from: refA, sourceSize: capturedMotionSize, to: mutable, targetSize: capturedForwardSize,
                        fused: capturedFused)
                {
                    let ready = CVReadOnlyPixelBuffer(mutable)
                    resolvedA = ready
                    if capturedEpochBox.current() == capturedEpoch {
                        capturedForwardCache.insert(key: capturedPrevKey, value: ready)
                    }
                }
                if resolvedB == nil, let mutable = outB?.take(),
                    Self.shrinkNV12HalfOnCPU(
                        from: refB, sourceSize: capturedMotionSize, to: mutable, targetSize: capturedForwardSize,
                        fused: capturedFused)
                {
                    let ready = CVReadOnlyPixelBuffer(mutable)
                    resolvedB = ready
                    if capturedEpochBox.current() == capturedEpoch {
                        capturedForwardCache.insert(key: capturedCurrKey, value: ready)
                    }
                }
                guard capturedEpochBox.current() == capturedEpoch else { return }
                if let resolvedA, let resolvedB,
                    let forward = try? await forwardSession.motion(of: resolvedA, comparedTo: resolvedB, flags: [])
                        .motionVector
                {
                    guard capturedEpochBox.current() == capturedEpoch else { return }
                    handle.recordForward(forward, finishedAt: mediaHostTime())
                }
            }
        }
        activeMotionHandle = handle
        return handle
    }

    private final class RetainedMotionInputs: @unchecked Sendable {
        let items: [Any]
        init(_ items: [Any]) { self.items = items }
    }

    /// Asynchronously encodes `selectMotion` into a bounded 3-slot private texture pool synced via `MTLSharedEvent`
    /// without blocking the caller or passing `CVMetalTexture` across threads. Returns `nil` if the pool is full
    /// or mapping fails so the preview pass falls back transparently to inline `previewSelectMotion`.
    func precomputeMotionDetail(
        previousLow: CVReadOnlyPixelBuffer, currentLow: CVReadOnlyPixelBuffer,
        midpoint: CVReadOnlyPixelBuffer, phase: Float, motionField: MotionFields,
        isHDR10PQ: Bool, sharpenStrength: Float? = nil, lowSize: VideoSize? = nil,
        selectPreviousLow: CVReadOnlyPixelBuffer? = nil, selectCurrentLow: CVReadOnlyPixelBuffer? = nil,
        selectLowSize: VideoSize? = nil,
        previousFull: CVReadOnlyPixelBuffer? = nil, currentFull: CVReadOnlyPixelBuffer? = nil,
        preVTHUDInpaintApplied: Bool = false
    ) -> PrecomputedMotionDetail? {
        guard detailMode.usesMotion else { return nil }
        let activeLow = lowSize ?? low
        let activeSelectLow = selectLowSize ?? activeLow
        let selectPrevBuffer = selectPreviousLow ?? previousLow
        let selectCurrBuffer = selectCurrentLow ?? currentLow
        if motionDetailPool == nil {
            motionDetailPool = MotionDetailSlotPool(device: device, selectSize: selectSize)
        }
        guard let pool = motionDetailPool else { return nil }
        guard let lowA = try? planes(selectPrevBuffer, size: activeSelectLow),
            let lowB = try? planes(selectCurrBuffer, size: activeSelectLow),
            let lowMid = try? planes(midpoint, size: activeLow)
        else { return nil }
        var fullAView: CVMetalTexture?
        var fullBView: CVMetalTexture?
        let subpixelMVRefine = subpixelMVRefineOverride ?? Self.subpixelMVRefineEnabled
        let sampledMid = selectSize != activeLow
        let hd1080SharpnessRescue = !sampledMid && (hd1080SharpnessRescueOverride ?? Self.hd1080SharpnessRescueEnabled)
        if subpixelMVRefine || hd1080SharpnessRescue {
            previousFull?.withUnsafeBuffer { pixel in
                fullAView = try? texture(pixel, format: .r8Unorm, size: input, plane: 0)
            }
            currentFull?.withUnsafeBuffer { pixel in
                fullBView = try? texture(pixel, format: .r8Unorm, size: input, plane: 0)
            }
        }
        let fullATexture = fullAView.flatMap { CVMetalTextureGetTexture($0) } ?? lowA.luma
        let fullBTexture = fullBView.flatMap { CVMetalTextureGetTexture($0) } ?? lowB.luma
        var motionView: CVMetalTexture?
        var forwardMotionView: CVMetalTexture?
        motionField.backward.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else { return }
            let size = VideoSize(width: CVPixelBufferGetWidth(pixel), height: CVPixelBufferGetHeight(pixel))
            motionView = try? texture(pixel, format: .rg16Float, size: size)
        }
        if let forward = motionField.forward {
            forward.withUnsafeBuffer { pixel in
                guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else { return }
                let size = VideoSize(width: CVPixelBufferGetWidth(pixel), height: CVPixelBufferGetHeight(pixel))
                forwardMotionView = try? texture(pixel, format: .rg16Float, size: size)
            }
        }
        guard let motionTexture = motionView.flatMap({ CVMetalTextureGetTexture($0) }) else { return nil }
        let forwardMotionTexture = forwardMotionView.flatMap { CVMetalTextureGetTexture($0) }
        let resolvedReferencePQ =
            hdr10ReferencePQOverride ?? PreviewImageRenderer.hdr10ReferencePQEnabled
        let hdrBits =
            isHDR10PQ
            ? PreviewImageRenderer.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
        let hudDehalo = hudDehaloOverride ?? Self.hudDehaloEnabled
        let strictFB = strictFBConsistencyOverride ?? Self.strictFBConsistencyEnabled
        let mvGridAlign = mvGridAlignOverride ?? Self.mvGridAlignEnabled
        let motionOOBGuard = motionOOBGuardOverride ?? Self.motionOOBGuardEnabled
        let staticContourGuard = staticContourGuardOverride ?? Self.staticContourGuardEnabled
        let bilateralFlowRescue =
            (sampledMid && (bilateralFlowRescueOverride ?? Self.bilateralFlowRescueEnabled))
            || hd1080SharpnessRescue
        let chromaStaticAnchor = chromaStaticAnchorOverride ?? Self.chromaStaticAnchorEnabled
        let useSpecialized = specializedSelectMotionOverride ?? Self.specializedSelectMotionEnabled
        let wantsAnchorMap =
            useSpecialized && activeSelectLow == selectSize
            && selectSize.width == motionTexture.width * 16
            && selectSize.height == motionTexture.height * 16
            && (staticContourGuard || hd1080SharpnessRescue || (sampledMid && bilateralFlowRescue))
        guard
            let token = pool.acquire(
                hasForward: forwardMotionTexture != nil, wantsAnchorMap: wantsAnchorMap,
                anchorChromaContrast: chromaStaticAnchor)
        else { return nil }
        guard let command = queue.makeCommandBuffer(), let select = command.makeComputeCommandEncoder() else {
            return nil
        }
        lastPrecomputedHDRModeBits = hdrBits
        var motionFlags =
            hdrBits | (hudDehalo ? 8 : 0) | (Self.shaderSafeFiniteEnabled ? 16 : 0) | (strictFB ? 32 : 0)
            | (mvGridAlign ? 64 : 0) | (motionOOBGuard ? 256 : 0)
            | (staticContourGuard ? 512 : 0) | (bilateralFlowRescue ? 1024 : 0)
        motionFlags |=
            (subpixelMVRefine ? 2048 : 0) | (hd1080SharpnessRescue ? 4096 : 0)
            | (chromaStaticAnchor ? 16384 : 0) | (preVTHUDInpaintApplied ? 32768 : 0)
        var weights = SIMD4<Float>(
            phase, restoresStaticPixels ? 1 : 0, sharpenStrength ?? detailMode.sharpenStrength,
            Float(motionSize.width))
        var motionParams = SIMD4<Float>(
            1 / Float(motionSize.width), 1 / Float(motionSize.height),
            Float(motionSize.width) / Float(forwardMotionSize.width),
            Float(motionFlags))
        let selectRetained = encodeSelectMotionPass(
            encoder: select,
            lowA: (lowA.luma, lowA.chroma), lowB: (lowB.luma, lowB.chroma),
            lowMidLuma: lowMid.luma, lowMidChroma: lowMid.chroma, motionTexture: motionTexture,
            forwardMotionTexture: forwardMotionTexture,
            fullALuma: fullATexture, fullBLuma: fullBTexture, detailOut: token.texture,
            activeSelectLow: activeSelectLow, sampledMid: sampledMid,
            staticContourGuard: staticContourGuard, hd1080SharpnessRescue: hd1080SharpnessRescue,
            bilateralFlowRescue: bilateralFlowRescue, chromaStaticAnchor: chromaStaticAnchor,
            motionFlags: motionFlags, anchorTarget: token.anchorTexture,
            preVTHUDInpaintApplied: preVTHUDInpaintApplied,
            selectPairIDs: (ObjectIdentifier(selectPrevBuffer), ObjectIdentifier(selectCurrBuffer)),
            weights: &weights, motionParams: &motionParams)
        select.endEncoding()
        command.encodeSignalEvent(token.event, value: token.signalValue)
        var retainedList: [Any] = [
            token, selectPrevBuffer, selectCurrBuffer, midpoint, motionField.backward, lowA, lowB, lowMid,
        ]
        retainedList.append(contentsOf: selectRetained)
        if let fullAView { retainedList.append(fullAView) }
        if let fullBView { retainedList.append(fullBView) }
        if let previousFull { retainedList.append(previousFull) }
        if let currentFull { retainedList.append(currentFull) }
        if let motionView { retainedList.append(motionView) }
        if let forwardMotionView { retainedList.append(forwardMotionView) }
        if let forward = motionField.forward { retainedList.append(forward) }
        let retained = RetainedMotionInputs(retainedList)
        command.addCompletedHandler { _ in withExtendedLifetime(retained) {} }
        command.commit()
        flushTextureCacheIfDue()
        return token
    }

    /// Builds a read-only recipe so `PreviewImageRenderer` can execute `selectMotion` and midpoint merge
    /// directly into the 10-bit preview drawable without an intermediate 4K 420v pass or CPU wait.
    func makePreviewRecipe(
        previous: VideoFrame, current: VideoFrame, previousLow: CVReadOnlyPixelBuffer,
        currentLow: CVReadOnlyPixelBuffer, midpoint: CVReadOnlyPixelBuffer, phase: Float,
        motionField: MotionFields? = nil, sharpenStrength: Float? = nil,
        precomputeMotionDetail: Bool = HybridInterpolator.precomputeMotionDetailEnabled,
        lowSize: VideoSize? = nil,
        selectPreviousLow: CVReadOnlyPixelBuffer? = nil, selectCurrentLow: CVReadOnlyPixelBuffer? = nil,
        selectLowSize: VideoSize? = nil, preVTHUDInpaintApplied: Bool = false
    ) -> HybridPreviewRecipe? {
        func isDirectNV12(_ buffer: CVReadOnlyPixelBuffer) -> (valid: Bool, hdr10: Bool) {
            buffer.withUnsafeBuffer { pixel in
                guard CVPixelBufferGetIOSurface(pixel) != nil,
                    CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    CVPixelBufferGetPlaneCount(pixel) == 2,
                    CVPixelBufferGetWidthOfPlane(pixel, 0) == input.width,
                    CVPixelBufferGetHeightOfPlane(pixel, 0) == input.height,
                    input.width.isMultiple(of: 2), input.height.isMultiple(of: 2),
                    CVPixelBufferGetWidthOfPlane(pixel, 1) == input.width / 2,
                    CVPixelBufferGetHeightOfPlane(pixel, 1) == input.height / 2,
                    ((CVBufferCopyAttachment(pixel, kCVImageBufferFieldCountKey, nil) as? NSNumber)?.intValue ?? 1)
                        == 1,
                    PixelConverter.chromaSitingOffset(of: pixel) != nil
                else { return (false, false) }
                let hdr10 = PixelConverter.isHDR10PQ(pixel)
                let matrix = CVBufferCopyAttachment(pixel, kCVImageBufferYCbCrMatrixKey, nil) as? String
                if hdr10 {
                    let ok =
                        matrix == nil
                        || matrix == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String
                        || matrix == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String
                    return (ok, true)
                }
                guard let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil),
                    CFEqual(colorSpace, PixelConverter.rec709),
                    matrix == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String
                else { return (false, false) }
                return (true, false)
            }
        }
        func isDirectBGRA(_ buffer: CVReadOnlyPixelBuffer) -> (valid: Bool, hdr10: Bool, needsRec709: Bool) {
            buffer.withUnsafeBuffer { pixel in
                guard CVPixelBufferGetIOSurface(pixel) != nil,
                    CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA,
                    CVPixelBufferGetWidth(pixel) == input.width,
                    CVPixelBufferGetHeight(pixel) == input.height,
                    ((CVBufferCopyAttachment(pixel, kCVImageBufferFieldCountKey, nil) as? NSNumber)?.intValue ?? 1)
                        == 1
                else { return (false, false, false) }
                let isHDR10 = PixelConverter.isHDR10PQ(pixel)
                let needsRec709: Bool
                if isHDR10 {
                    needsRec709 = false
                } else if let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil) {
                    if CFEqual(colorSpace, PixelConverter.rec709) {
                        needsRec709 = true
                    } else if CFEqual(colorSpace, PixelConverter.sRGB) {
                        needsRec709 = false
                    } else {
                        return (false, false, false)
                    }
                } else if let transfer = CVBufferCopyAttachment(pixel, kCVImageBufferTransferFunctionKey, nil)
                    as? String
                {
                    if transfer == kCVImageBufferTransferFunction_ITU_R_709_2 as String {
                        needsRec709 = true
                    } else if transfer == kCVImageBufferTransferFunction_sRGB as String {
                        needsRec709 = false
                    } else {
                        return (false, false, false)
                    }
                } else {
                    needsRec709 = false
                }
                return (true, isHDR10, needsRec709)
            }
        }
        let prevCheck = isDirectNV12(previous.pixelBuffer)
        let currCheck = isDirectNV12(current.pixelBuffer)
        let recipeHDR10: Bool
        let recipeIsBGRA: Bool
        if prevCheck.valid && currCheck.valid && prevCheck.hdr10 == currCheck.hdr10 {
            recipeHDR10 = prevCheck.hdr10
            recipeIsBGRA = false
        } else if deferredBGRAComposeOverride ?? Self.deferredBGRAComposeEnabled {
            let prevBGRA = isDirectBGRA(previous.pixelBuffer)
            let currBGRA = isDirectBGRA(current.pixelBuffer)
            guard prevBGRA.valid, currBGRA.valid, prevBGRA.hdr10 == currBGRA.hdr10,
                prevBGRA.needsRec709 == currBGRA.needsRec709
            else { return nil }
            recipeHDR10 = prevBGRA.hdr10
            recipeIsBGRA = true
        } else {
            return nil
        }
        let activeLow = lowSize ?? low
        let resolvedSelectPrev =
            selectPreviousLow
            ?? (activeLow != selectSize && motionSize == selectSize
                ? cachedMotionLow.first(where: { $0.source === previous.pixelBuffer })?.low : nil)
        let resolvedSelectCurr =
            selectCurrentLow
            ?? (activeLow != selectSize && motionSize == selectSize
                ? cachedMotionLow.first(where: { $0.source === current.pixelBuffer })?.low : nil)
        let resolvedSelectLowSize: VideoSize? =
            (resolvedSelectPrev != nil && resolvedSelectCurr != nil)
            ? (selectLowSize ?? motionSize) : nil
        let precomputed: PrecomputedMotionDetail?
        if precomputeMotionDetail, !recipeIsBGRA, let motionField {
            precomputed = self.precomputeMotionDetail(
                previousLow: previousLow, currentLow: currentLow, midpoint: midpoint,
                phase: phase, motionField: motionField, isHDR10PQ: recipeHDR10,
                sharpenStrength: sharpenStrength, lowSize: activeLow,
                selectPreviousLow: resolvedSelectPrev, selectCurrentLow: resolvedSelectCurr,
                selectLowSize: resolvedSelectLowSize,
                previousFull: previous.pixelBuffer, currentFull: current.pixelBuffer,
                preVTHUDInpaintApplied: preVTHUDInpaintApplied)
        } else {
            precomputed = nil
        }
        return HybridPreviewRecipe(
            previous: previous.pixelBuffer, current: current.pixelBuffer,
            previousLow: previousLow, currentLow: currentLow, midpoint: midpoint,
            motionBackward: recipeIsBGRA ? nil : motionField?.backward,
            motionForward: recipeIsBGRA ? nil : motionField?.forward,
            phase: phase, sharpenStrength: sharpenStrength ?? detailMode.sharpenStrength,
            restoresStaticPixels: restoresStaticPixels,
            inputSize: input, lowSize: activeLow, motionSize: motionSize, forwardMotionSize: forwardMotionSize,
            selectSize: selectSize, isHDR10PQ: recipeHDR10, isBGRA: recipeIsBGRA,
            precomputedMotionDetail: precomputed,
            selectPreviousLow: resolvedSelectPrev, selectCurrentLow: resolvedSelectCurr,
            selectLowSize: resolvedSelectLowSize, preVTHUDInpaintApplied: preVTHUDInpaintApplied)
    }

    /// Upscales VT's midpoint, restores unchanged source pixels, and optionally transfers native high-frequency
    /// detail or applies overshoot-clamped adaptive sharpening.
    func compose(
        previous: VideoFrame, current: VideoFrame, previousLow: CVReadOnlyPixelBuffer,
        currentLow: CVReadOnlyPixelBuffer, midpoint: CVReadOnlyPixelBuffer, phase: Float,
        motionField: MotionFields? = nil, sharpenStrength: Float? = nil, stabilizesSpatialDetail: Bool = false,
        lowSize: VideoSize? = nil,
        selectPreviousLow: CVReadOnlyPixelBuffer? = nil, selectCurrentLow: CVReadOnlyPixelBuffer? = nil,
        selectLowSize: VideoSize? = nil, preVTHUDInpaintApplied: Bool = false
    ) throws -> CVReadOnlyPixelBuffer {
        try autoreleasepool {
            let activeLow = lowSize ?? low
            guard let first = try reference(previous), let second = try reference(current) else {
                throw PipelineError(AppText("混合插帧不支持此源格式", "Hybrid interpolation does not support this source format."))
            }
            let lowA = try planes(previousLow, size: activeLow)
            let lowB = try planes(currentLow, size: activeLow)
            let lowMid = try planes(midpoint, size: activeLow)
            let resolvedSelectPrev =
                selectPreviousLow
                ?? (activeLow != selectSize && motionSize == selectSize
                    ? cachedMotionLow.first(where: { $0.source === previous.pixelBuffer })?.low : nil)
            let resolvedSelectCurr =
                selectCurrentLow
                ?? (activeLow != selectSize && motionSize == selectSize
                    ? cachedMotionLow.first(where: { $0.source === current.pixelBuffer })?.low : nil)
            let resolvedSelectSize = selectLowSize ?? motionSize
            let selectLowA: Planes
            let selectLowB: Planes
            if let resolvedSelectPrev, let resolvedSelectCurr,
                let mappedA = try? planes(resolvedSelectPrev, size: resolvedSelectSize),
                let mappedB = try? planes(resolvedSelectCurr, size: resolvedSelectSize)
            {
                selectLowA = mappedA
                selectLowB = mappedB
            } else {
                selectLowA = lowA
                selectLowB = lowB
            }
            var motionView: CVMetalTexture?
            var forwardMotionView: CVMetalTexture?
            if let motionField {
                try motionField.backward.withUnsafeBuffer { pixel in
                    guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else {
                        return
                    }
                    let size = VideoSize(
                        width: CVPixelBufferGetWidth(pixel), height: CVPixelBufferGetHeight(pixel))
                    motionView = try texture(pixel, format: .rg16Float, size: size)
                }
                if let forward = motionField.forward {
                    try forward.withUnsafeBuffer { pixel in
                        guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else {
                            return
                        }
                        let size = VideoSize(
                            width: CVPixelBufferGetWidth(pixel), height: CVPixelBufferGetHeight(pixel))
                        forwardMotionView = try texture(pixel, format: .rg16Float, size: size)
                    }
                }
            }
            let motionTexture = motionView.flatMap { CVMetalTextureGetTexture($0) }
            let forwardMotionTexture = forwardMotionView.flatMap { CVMetalTextureGetTexture($0) }
            let emitNV12 =
                outputsNV12 && first.chroma != nil && second.chroma != nil
                && input.width.isMultiple(of: 2) && input.height.isMultiple(of: 2)
            let isHDR10 = previous.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
            let isSourceSRGB =
                !emitNV12 && !isHDR10 && previous.pixelBuffer.withUnsafeBuffer { PixelConverter.isSRGB($0) }
            let output = try resolveOutputPool(nv12: emitNV12).makeMutable()
            let motionDetail = motionTexture != nil ? resolveMotionDetailTexture() : nil
            try output.withUnsafeBuffer { raw in
                if isHDR10 {
                    PixelConverter.attachHDR10PQ(to: raw)
                } else if isSourceSRGB {
                    PixelConverter.attachSRGB(to: raw)
                } else {
                    PixelConverter.attach709(to: raw)
                }
                guard let command = queue.makeCommandBuffer() else {
                    throw PipelineError(AppText("无法编码混合插帧", "Could not encode hybrid interpolation."))
                }
                let hudDehalo = hudDehaloOverride ?? Self.hudDehaloEnabled
                let iconEnvelope = iconEnvelopeOverride ?? Self.iconEnvelopeEnabled
                let adaptiveCAS = adaptiveCASOverride ?? Self.adaptiveCASEnabled
                let strictFB = strictFBConsistencyOverride ?? Self.strictFBConsistencyEnabled
                let mvGridAlign = mvGridAlignOverride ?? Self.mvGridAlignEnabled
                let motionOOBGuard = motionOOBGuardOverride ?? Self.motionOOBGuardEnabled
                let shaderGatherOpt = shaderGatherOptOverride ?? Self.shaderGatherOptEnabled
                let staticContourGuard = staticContourGuardOverride ?? Self.staticContourGuardEnabled
                let haloSuppress = haloSuppressOverride ?? Self.haloSuppressEnabled
                let sampledMid = selectSize != activeLow
                let subpixelMVRefine = subpixelMVRefineOverride ?? Self.subpixelMVRefineEnabled
                let hd1080SharpnessRescue =
                    !sampledMid && (hd1080SharpnessRescueOverride ?? Self.hd1080SharpnessRescueEnabled)
                let bilateralFlowRescue =
                    (sampledMid && (bilateralFlowRescueOverride ?? Self.bilateralFlowRescueEnabled))
                    || hd1080SharpnessRescue
                let vtBorderGuard = vtBorderGuardOverride ?? Self.vtBorderGuardEnabled
                let identityLow =
                    (identityHybridSitingFixOverride ?? Self.identityHybridSitingFixEnabled) && input == activeLow
                let resolvedReferencePQ =
                    hdr10ReferencePQOverride ?? PreviewImageRenderer.hdr10ReferencePQEnabled
                let hdrBits =
                    isHDR10
                    ? PreviewImageRenderer.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
                let chromaStaticAnchor = chromaStaticAnchorOverride ?? Self.chromaStaticAnchorEnabled
                var motionFlags =
                    hdrBits | (hudDehalo ? 8 : 0) | (Self.shaderSafeFiniteEnabled ? 16 : 0) | (strictFB ? 32 : 0)
                    | (mvGridAlign ? 64 : 0) | (motionOOBGuard ? 256 : 0)
                    | (staticContourGuard ? 512 : 0) | (bilateralFlowRescue ? 1024 : 0)
                motionFlags |=
                    (subpixelMVRefine ? 2048 : 0) | (hd1080SharpnessRescue ? 4096 : 0)
                    | (chromaStaticAnchor ? 16384 : 0) | (preVTHUDInpaintApplied ? 32768 : 0)
                var composeFlags =
                    hdrBits | (hudDehalo ? 4 : 0) | (stabilizesSpatialDetail ? 8 : 0)
                    | (iconEnvelope ? 16 : 0) | (adaptiveCAS ? 32 : 0) | (identityLow ? 64 : 0)
                    | (motionOOBGuard ? 256 : 0) | (shaderGatherOpt ? 512 : 0)
                composeFlags |=
                    (staticContourGuard ? 1024 : 0) | (haloSuppress ? 2048 : 0)
                    | (bilateralFlowRescue ? 4096 : 0) | (vtBorderGuard ? 8192 : 0)
                    | (chromaStaticAnchor ? 32768 : 0)
                var weights = SIMD4<Float>(
                    phase, restoresStaticPixels ? 1 : 0,
                    sharpenStrength ?? detailMode.sharpenStrength,
                    Float(composeFlags))
                var motionParams = SIMD4<Float>(
                    1 / Float(motionSize.width), 1 / Float(motionSize.height),
                    Float(motionSize.width) / Float(forwardMotionSize.width),
                    Float(motionFlags))
                let useMotion = motionTexture != nil && motionDetail != nil
                var selectRetained: [Any] = []
                if useMotion, let motionTexture, let motionDetail {
                    guard let select = command.makeComputeCommandEncoder() else {
                        throw PipelineError(AppText("无法编码运动筛选", "Could not encode motion selection."))
                    }
                    selectRetained = encodeSelectMotionPass(
                        encoder: select,
                        lowA: (selectLowA.luma, selectLowA.chroma), lowB: (selectLowB.luma, selectLowB.chroma),
                        lowMidLuma: lowMid.luma, lowMidChroma: lowMid.chroma, motionTexture: motionTexture,
                        forwardMotionTexture: forwardMotionTexture,
                        fullALuma: first.chroma != nil ? first.image : selectLowA.luma,
                        fullBLuma: second.chroma != nil ? second.image : selectLowB.luma,
                        detailOut: motionDetail,
                        activeSelectLow: selectLowSize ?? activeLow, sampledMid: sampledMid,
                        staticContourGuard: staticContourGuard, hd1080SharpnessRescue: hd1080SharpnessRescue,
                        bilateralFlowRescue: bilateralFlowRescue, chromaStaticAnchor: chromaStaticAnchor,
                        motionFlags: motionFlags, preVTHUDInpaintApplied: preVTHUDInpaintApplied,
                        selectPairIDs: (
                            ObjectIdentifier(resolvedSelectPrev ?? previousLow),
                            ObjectIdentifier(resolvedSelectCurr ?? currentLow)
                        ),
                        weights: &weights, motionParams: &motionParams)
                    select.endEncoding()
                }
                guard let merge = command.makeComputeCommandEncoder() else {
                    throw PipelineError(AppText("无法编码混合合成", "Could not encode hybrid composition."))
                }
                var retainedViews: [CVMetalTexture] = []
                if emitNV12, let aChroma = first.chroma, let bChroma = second.chroma {
                    let half = VideoSize(width: input.width / 2, height: input.height / 2)
                    let outYView = try texture(raw, format: .r8Unorm, size: input, plane: 0, usage: .shaderWrite)
                    let outUVView = try texture(raw, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
                    guard let outY = CVMetalTextureGetTexture(outYView),
                        let outUV = CVMetalTextureGetTexture(outUVView)
                    else { throw PipelineError(AppText("无法映射混合插帧 NV12 输出", "Could not map the hybrid NV12 output.")) }
                    retainedViews = [outYView, outUVView]
                    if input.width == activeLow.width * 2 && input.height == activeLow.height * 2 {
                        merge.setComputePipelineState(useMotion ? mergeDetailNV12Out2x : mergeNV12Out2x)
                    } else {
                        merge.setComputePipelineState(useMotion ? mergeDetailNV12Out : mergeNV12Out)
                    }
                    merge.setTexture(first.image, index: 0)
                    merge.setTexture(second.image, index: 1)
                    merge.setTexture(aChroma, index: 2)
                    merge.setTexture(bChroma, index: 3)
                    merge.setTexture(lowA.luma, index: 4)
                    merge.setTexture(lowA.chroma, index: 5)
                    merge.setTexture(lowB.luma, index: 6)
                    merge.setTexture(lowB.chroma, index: 7)
                    merge.setTexture(lowMid.luma, index: 8)
                    merge.setTexture(lowMid.chroma, index: 9)
                    merge.setTexture(outY, index: 10)
                    merge.setTexture(outUV, index: 11)
                    if useMotion, let motionDetail { merge.setTexture(motionDetail, index: 12) }
                    var offsets = SIMD4<Float>(first.offset.x, first.offset.y, second.offset.x, second.offset.y)
                    merge.setBytes(&offsets, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                    merge.setBytes(&weights, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    merge.dispatchThreads(
                        MTLSize(width: half.width, height: half.height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                } else {
                    let resultView = try texture(raw, format: .bgra8Unorm, size: input, usage: .shaderWrite)
                    guard let result = CVMetalTextureGetTexture(resultView) else {
                        throw PipelineError(AppText("无法编码混合插帧", "Could not encode hybrid interpolation."))
                    }
                    retainedViews = [resultView]
                    if first.chroma == nil {
                        merge.setComputePipelineState(useMotion ? mergeDetailBGRA : mergeBGRA)
                    } else {
                        merge.setComputePipelineState(useMotion ? mergeDetailNV12 : mergeNV12)
                    }
                    merge.setTexture(first.image, index: 0)
                    merge.setTexture(second.image, index: 1)
                    if let a = first.chroma, let b = second.chroma {
                        merge.setTexture(a, index: 2)
                        merge.setTexture(b, index: 3)
                    }
                    merge.setTexture(lowA.luma, index: 4)
                    merge.setTexture(lowA.chroma, index: 5)
                    merge.setTexture(lowB.luma, index: 6)
                    merge.setTexture(lowB.chroma, index: 7)
                    merge.setTexture(lowMid.luma, index: 8)
                    merge.setTexture(lowMid.chroma, index: 9)
                    merge.setTexture(result, index: 10)
                    if useMotion, let motionDetail { merge.setTexture(motionDetail, index: 11) }
                    var offsets = SIMD4<Float>(first.offset.x, first.offset.y, second.offset.x, second.offset.y)
                    merge.setBytes(&offsets, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                    merge.setBytes(&weights, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    merge.dispatchThreads(
                        MTLSize(width: input.width, height: input.height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                merge.endEncoding()
                withExtendedLifetime(
                    (
                        first, second, lowA, lowB, selectLowA, selectLowB, lowMid, motionView, forwardMotionView,
                        retainedViews, selectRetained
                    )
                ) {
                    command.commit()
                    command.waitUntilCompleted()
                }
                flushTextureCacheIfDue()
                if let error = command.error { throw error }
                guard command.status == .completed else {
                    throw PipelineError(AppText("混合插帧GPU没有完成", "GPU hybrid interpolation did not complete."))
                }
            }
            return CVReadOnlyPixelBuffer(output)
        }
    }

    private struct Source {
        let image: any MTLTexture
        let chroma: (any MTLTexture)?
        let offset: SIMD2<Float>
        let views: [CVMetalTexture]
    }

    private struct Planes {
        let luma: any MTLTexture
        let chroma: any MTLTexture
        let views: [CVMetalTexture]
    }

    private func reference(_ frame: VideoFrame) throws -> Source? {
        var source: Source?
        try frame.pixelBuffer.withUnsafeBuffer { pixel in
            let format = CVPixelBufferGetPixelFormatType(pixel)
            if format == kCVPixelFormatType_32BGRA {
                let view = try texture(pixel, format: .bgra8Unorm, size: input)
                guard let image = CVMetalTextureGetTexture(view) else { return }
                source = Source(image: image, chroma: nil, offset: .zero, views: [view])
                return
            }
            guard format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, CVPixelBufferGetPlaneCount(pixel) == 2,
                CVPixelBufferGetWidthOfPlane(pixel, 0) == input.width,
                CVPixelBufferGetHeightOfPlane(pixel, 0) == input.height
            else { return }
            let siting = PixelConverter.chromaSitingOffset(of: pixel) ?? .zero
            let luma = try texture(pixel, format: .r8Unorm, size: input)
            let chroma = try texture(
                pixel, format: .rg8Unorm, size: VideoSize(width: input.width / 2, height: input.height / 2), plane: 1)
            guard let lumaTexture = CVMetalTextureGetTexture(luma), let chromaTexture = CVMetalTextureGetTexture(chroma)
            else { return }
            source = Source(
                image: lumaTexture, chroma: chromaTexture,
                offset: siting / SIMD2(Float(input.width), Float(input.height)), views: [luma, chroma])
        }
        return source
    }

    private func planes(_ buffer: CVReadOnlyPixelBuffer, size: VideoSize) throws -> Planes {
        var result: Planes?
        try buffer.withUnsafeBuffer { pixel in
            let luma = try texture(pixel, format: .r8Unorm, size: size)
            let chroma = try texture(
                pixel, format: .rg8Unorm, size: VideoSize(width: size.width / 2, height: size.height / 2), plane: 1)
            guard let lumaTexture = CVMetalTextureGetTexture(luma), let chromaTexture = CVMetalTextureGetTexture(chroma)
            else { return }
            result = Planes(luma: lumaTexture, chroma: chromaTexture, views: [luma, chroma])
        }
        guard let result else {
            throw PipelineError(AppText("无法映射混合插帧的 420v 平面", "Could not map the hybrid 420v planes."))
        }
        return result
    }

    private func texture(
        _ pixel: CVPixelBuffer, format: MTLPixelFormat, size: VideoSize, plane: Int = 0,
        usage: MTLTextureUsage = .shaderRead
    ) throws -> CVMetalTexture {
        var result: CVMetalTexture?
        let attributes = [kCVMetalTextureUsage as String: usage.rawValue] as CFDictionary
        guard
            CVMetalTextureCacheCreateTextureFromImage(
                nil, cache, pixel, attributes, format, size.width, size.height, plane, &result) == kCVReturnSuccess,
            let result, CVMetalTextureGetTexture(result) != nil
        else { throw PipelineError(AppText("无法映射混合插帧纹理", "Could not map the hybrid interpolation textures.")) }
        return result
    }

    private func flushTextureCacheIfDue() {
        guard PreviewImageRenderer.periodicTextureCacheFlushEnabled else { return }
        textureCacheFlushCounter &+= 1
        if textureCacheFlushCounter >= 60 {
            textureCacheFlushCounter = 0
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    /// Halves a 420v Rec.709 surface on the CPU using SIMD halving adds (ARM64 urhadd/uhadd), matching
    /// `shrinkLuma`/`shrinkChroma` across all six supported chroma sitings without a GPU round trip.
    /// When `fused` is true, large 4K -> 1080p surfaces execute luma and chroma inside one 4-strip parallel barrier.
    static func shrinkNV12HalfOnCPU(
        from source: CVReadOnlyPixelBuffer, sourceSize: VideoSize,
        to destination: borrowing CVMutablePixelBuffer, targetSize: VideoSize,
        fused: Bool = HybridInterpolator.fusedCPUShrinkEnabled
    ) -> Bool {
        source.withUnsafeBuffer { src in
            guard CVPixelBufferGetPixelFormatType(src) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                CVPixelBufferGetPlaneCount(src) == 2,
                CVPixelBufferGetWidthOfPlane(src, 0) == sourceSize.width,
                CVPixelBufferGetHeightOfPlane(src, 0) == sourceSize.height,
                sourceSize.width == targetSize.width * 2, sourceSize.height == targetSize.height * 2,
                targetSize.width % 16 == 0, targetSize.width > 0, targetSize.height > 0,
                (targetSize.width / 2) * 2 % 16 == 0, targetSize.height % 2 == 0,
                let siting = PixelConverter.chromaSitingOffset(of: src),
                siting.x == 0 || siting.x == 0.5,
                siting.y == 0 || siting.y == 0.5 || siting.y == -0.5
            else { return false }
            return destination.withUnsafeBuffer { dst in
                guard CVPixelBufferLockBaseAddress(src, .readOnly) == kCVReturnSuccess else { return false }
                defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
                guard CVPixelBufferLockBaseAddress(dst, []) == kCVReturnSuccess else { return false }
                defer { CVPixelBufferUnlockBaseAddress(dst, []) }
                guard let srcY = CVPixelBufferGetBaseAddressOfPlane(src, 0),
                    let dstY = CVPixelBufferGetBaseAddressOfPlane(dst, 0),
                    let srcUV = CVPixelBufferGetBaseAddressOfPlane(src, 1),
                    let dstUV = CVPixelBufferGetBaseAddressOfPlane(dst, 1)
                else { return false }
                let srcYRow = CVPixelBufferGetBytesPerRowOfPlane(src, 0)
                let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(dst, 0)
                let srcUVRow = CVPixelBufferGetBytesPerRowOfPlane(src, 1)
                let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(dst, 1)
                let lowChromaBytes = targetSize.width
                let lowChromaHeight = targetSize.height / 2
                let srcChromaHeight = sourceSize.height / 2
                guard srcYRow >= sourceSize.width, dstYRow >= targetSize.width,
                    srcUVRow >= sourceSize.width, dstUVRow >= lowChromaBytes
                else { return false }

                if fused && targetSize.width * targetSize.height >= 1_000_000 {
                    let srcYAddr = Int(bitPattern: srcY)
                    let dstYAddr = Int(bitPattern: dstY)
                    let srcUVAddr = Int(bitPattern: srcUV)
                    let dstUVAddr = Int(bitPattern: dstUV)
                    let strips = 4
                    DispatchQueue.concurrentPerform(iterations: strips) { strip in
                        let startY = strip * targetSize.height / strips
                        let endY = (strip + 1) * targetSize.height / strips
                        if endY > startY,
                            let ySrc = UnsafeRawPointer(bitPattern: srcYAddr),
                            let yDst = UnsafeMutableRawPointer(bitPattern: dstYAddr)
                        {
                            Self.shrinkLumaRows(
                                from: ySrc, sourceRow: srcYRow, to: yDst, destinationRow: dstYRow,
                                width: targetSize.width, startY: startY, endY: endY)
                        }
                        let startUV = strip * lowChromaHeight / strips
                        let endUV = (strip + 1) * lowChromaHeight / strips
                        if endUV > startUV,
                            let uvSrc = UnsafeRawPointer(bitPattern: srcUVAddr),
                            let uvDst = UnsafeMutableRawPointer(bitPattern: dstUVAddr)
                        {
                            Self.shrinkChromaRows(
                                from: uvSrc, sourceRow: srcUVRow, sourceHeight: srcChromaHeight,
                                to: uvDst, destinationRow: dstUVRow, rowBytes: lowChromaBytes,
                                startY: startUV, endY: endUV, siting: siting)
                        }
                    }
                } else {
                    Self.shrinkLumaHalf(
                        from: srcY, sourceRow: srcYRow, to: dstY, destinationRow: dstYRow,
                        width: targetSize.width, height: targetSize.height)
                    Self.shrinkChromaHalf(
                        from: srcUV, sourceRow: srcUVRow, sourceHeight: srcChromaHeight,
                        to: dstUV, destinationRow: dstUVRow,
                        rowBytes: lowChromaBytes, height: lowChromaHeight, siting: siting)
                }
                CVPixelBufferFillExtendedPixels(dst)
                PixelConverter.attach709(to: dst)
                return true
            }
        }
    }

    @inline(__always)
    private static func urhadd(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> SIMD16<UInt8> {
        (a | b) &- ((a ^ b) &>> 1)
    }

    @inline(__always)
    private static func uhadd(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> SIMD16<UInt8> {
        (a & b) &+ ((a ^ b) &>> 1)
    }

    /// (3*a + 4*b + c) / 8 without widening, matching the +0.25 texel shift of left/top siting.
    @inline(__always)
    private static func weighted341(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>, _ c: SIMD16<UInt8>) -> SIMD16<UInt8> {
        uhadd(b, urhadd(a, urhadd(a, c)))
    }

    private static func shrinkLumaRows(
        from srcBase: UnsafeRawPointer, sourceRow: Int, to dstBase: UnsafeMutableRawPointer, destinationRow: Int,
        width: Int, startY: Int, endY: Int
    ) {
        for y in startY..<endY {
            let r0 = srcBase.advanced(by: (y * 2) * sourceRow)
            let r1 = srcBase.advanced(by: (y * 2 + 1) * sourceRow)
            let out = dstBase.advanced(by: y * destinationRow)
            var x = 0
            while x < width {
                let sx = x * 2
                let v0 = urhadd(
                    r0.loadUnaligned(fromByteOffset: sx, as: SIMD16<UInt8>.self),
                    r1.loadUnaligned(fromByteOffset: sx, as: SIMD16<UInt8>.self))
                let v1 = urhadd(
                    r0.loadUnaligned(fromByteOffset: sx + 16, as: SIMD16<UInt8>.self),
                    r1.loadUnaligned(fromByteOffset: sx + 16, as: SIMD16<UInt8>.self))
                let even = SIMD16<UInt8>(lowHalf: v0.evenHalf, highHalf: v1.evenHalf)
                let odd = SIMD16<UInt8>(lowHalf: v0.oddHalf, highHalf: v1.oddHalf)
                out.storeBytes(of: uhadd(even, odd), toByteOffset: x, as: SIMD16<UInt8>.self)
                x += 16
            }
        }
    }

    private static func shrinkLumaHalf(
        from src: UnsafeRawPointer, sourceRow: Int, to dst: UnsafeMutableRawPointer, destinationRow: Int,
        width: Int, height: Int
    ) {
        let srcAddr = Int(bitPattern: src)
        let dstAddr = Int(bitPattern: dst)
        let strips = width * height >= 1_000_000 ? 4 : 1
        let work: @Sendable (Int) -> Void = { strip in
            let startY = strip * height / strips
            let endY = (strip + 1) * height / strips
            guard endY > startY,
                let srcBase = UnsafeRawPointer(bitPattern: srcAddr),
                let dstBase = UnsafeMutableRawPointer(bitPattern: dstAddr)
            else { return }
            Self.shrinkLumaRows(
                from: srcBase, sourceRow: sourceRow, to: dstBase, destinationRow: destinationRow,
                width: width, startY: startY, endY: endY)
        }
        if strips > 1 {
            DispatchQueue.concurrentPerform(iterations: strips, execute: work)
        } else {
            work(0)
        }
    }

    private static func shrinkChromaRows(
        from srcBase: UnsafeRawPointer, sourceRow: Int, sourceHeight: Int,
        to dstBase: UnsafeMutableRawPointer, destinationRow: Int,
        rowBytes: Int, startY: Int, endY: Int, siting: SIMD2<Float>
    ) {
        let shiftRight = siting.x > 0
        let shiftDown = siting.y > 0
        let shiftUp = siting.y < 0
        for y in startY..<endY {
            let y0 = y * 2
            let y1 = y0 + 1
            let r0 = srcBase.advanced(by: y0 * sourceRow)
            let r1 = srcBase.advanced(by: y1 * sourceRow)
            let rExtra: UnsafeRawPointer?
            if shiftDown {
                rExtra = srcBase.advanced(by: min(y0 + 2, sourceHeight - 1) * sourceRow)
            } else if shiftUp {
                rExtra = srcBase.advanced(by: max(y0 - 1, 0) * sourceRow)
            } else {
                rExtra = nil
            }
            let out = dstBase.advanced(by: y * destinationRow)
            @inline(__always)
            func vertical(_ byteOffset: Int) -> SIMD16<UInt8> {
                let a = r0.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                let b = r1.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                guard let rExtra else { return urhadd(a, b) }
                let extra = rExtra.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                return shiftDown ? weighted341(a, b, extra) : weighted341(b, a, extra)
            }
            @inline(__always)
            func verticalPair(_ byteOffset: Int) -> UInt16 {
                let a = r0.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                let b = r1.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                let result: SIMD2<UInt8>
                if let rExtra {
                    let extra = rExtra.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                    let p0 = shiftDown ? a : b
                    let p1 = shiftDown ? b : a
                    let avg02 = (p0 | extra) &- ((p0 ^ extra) &>> 1)
                    let avg0 = (p0 | avg02) &- ((p0 ^ avg02) &>> 1)
                    result = (p1 & avg0) &+ ((p1 ^ avg0) &>> 1)
                } else {
                    result = (a | b) &- ((a ^ b) &>> 1)
                }
                return unsafeBitCast(result, to: UInt16.self)
            }
            var x = 0
            while x < rowBytes {
                let sx = x * 2
                let u0 = unsafeBitCast(vertical(sx), to: SIMD8<UInt16>.self)
                let u1 = unsafeBitCast(vertical(sx + 16), to: SIMD8<UInt16>.self)
                let p0Pairs = SIMD8<UInt16>(lowHalf: u0.evenHalf, highHalf: u1.evenHalf)
                let p1Pairs = SIMD8<UInt16>(lowHalf: u0.oddHalf, highHalf: u1.oddHalf)
                let p0 = unsafeBitCast(p0Pairs, to: SIMD16<UInt8>.self)
                let p1 = unsafeBitCast(p1Pairs, to: SIMD16<UInt8>.self)
                if !shiftRight {
                    out.storeBytes(of: uhadd(p0, p1), toByteOffset: x, as: SIMD16<UInt8>.self)
                } else {
                    let nextPair = x + 16 < rowBytes ? verticalPair(sx + 32) : p1Pairs[7]
                    let p2Pairs = SIMD8<UInt16>(
                        p0Pairs[1], p0Pairs[2], p0Pairs[3], p0Pairs[4],
                        p0Pairs[5], p0Pairs[6], p0Pairs[7], nextPair)
                    let p2 = unsafeBitCast(p2Pairs, to: SIMD16<UInt8>.self)
                    out.storeBytes(of: weighted341(p0, p1, p2), toByteOffset: x, as: SIMD16<UInt8>.self)
                }
                x += 16
            }
        }
    }

    private static func shrinkChromaHalf(
        from src: UnsafeRawPointer, sourceRow: Int, sourceHeight: Int,
        to dst: UnsafeMutableRawPointer, destinationRow: Int,
        rowBytes: Int, height: Int, siting: SIMD2<Float>
    ) {
        let srcAddr = Int(bitPattern: src)
        let dstAddr = Int(bitPattern: dst)
        let strips = rowBytes * height >= 500_000 ? 4 : 1
        let work: @Sendable (Int) -> Void = { strip in
            let startY = strip * height / strips
            let endY = (strip + 1) * height / strips
            guard endY > startY,
                let srcBase = UnsafeRawPointer(bitPattern: srcAddr),
                let dstBase = UnsafeMutableRawPointer(bitPattern: dstAddr)
            else { return }
            Self.shrinkChromaRows(
                from: srcBase, sourceRow: sourceRow, sourceHeight: sourceHeight,
                to: dstBase, destinationRow: destinationRow,
                rowBytes: rowBytes, startY: startY, endY: endY, siting: siting)
        }
        if strips > 1 {
            DispatchQueue.concurrentPerform(iterations: strips, execute: work)
        } else {
            work(0)
        }
    }
}
