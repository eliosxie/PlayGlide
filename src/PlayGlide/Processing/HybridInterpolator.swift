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
    /// occlusion estimation is enabled.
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
        /// Snapshot the fields and the wait outcome together. The worker may finish before
        /// the caller resumes, so reading isFinished afterwards loses the timeout.
        struct WaitResult: Sendable {
            let fields: MotionFields?
            let timedOut: Bool
        }

        private struct State: Sendable {
            var startedAt: Double?
            var backward: CVReadOnlyPixelBuffer?
            var backwardFinishedAt: Double?
            var forward: CVReadOnlyPixelBuffer?
            var forwardFinishedAt: Double?
            var finished = false
            typealias Waiter = (
                continuation: CheckedContinuation<WaitResult, Never>, timeout: Task<Void, Never>?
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
                    [State.Waiter]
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
                waiter.continuation.resume(returning: WaitResult(fields: result, timedOut: false))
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
        func wait(budget seconds: Double) async -> WaitResult {
            if let immediate = state.withLock({ state -> WaitResult? in
                guard state.finished || !seconds.isFinite || seconds <= 0 else { return nil }
                return WaitResult(fields: state.currentBest, timedOut: !state.finished)
            }) {
                return immediate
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
                    continuation.resume(returning: WaitResult(fields: registered.best, timedOut: false))
                    return
                }
                let timeoutTask = Task { [self] in
                    try? await Task.sleep(nanoseconds: timeoutNanos)
                    guard !Task.isCancelled else { return }
                    let timedOut = self.state.withLock {
                        state -> (CheckedContinuation<WaitResult, Never>, MotionFields?)? in
                        guard let pending = state.waiters.removeValue(forKey: waiterID) else { return nil }
                        return (pending.continuation, state.currentBest)
                    }
                    if let (pending, best) = timedOut {
                        pending.resume(returning: WaitResult(fields: best, timedOut: true))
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

    struct SelectMotionSpecKey: Hashable, Sendable {
        let hasForwardMotion: Bool
        let sampleMid: Bool
        let useAnchorMap: Bool
        let restoresStatic: Bool
        let motionFlags: UInt32
        let computeFastPath: Bool
    }

    final class SelectMotionPipelineCache: Sendable {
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

    struct HybridPipelines: Sendable {
        let loadedFromPrecompiledMetallib: Bool
        let library: any MTLLibrary
        let shrinkLuma: any MTLComputePipelineState
        let shrinkChroma: any MTLComputePipelineState
        let buildStaticAnchorMap: any MTLComputePipelineState
        let updateHUDPersistMap: any MTLComputePipelineState
        let updateHUDPersistMapFast: any MTLComputePipelineState
        let poolOpqZoneRaw4x: any MTLComputePipelineState
        let poolGradZoneSparseTG4x: any MTLComputePipelineState
        let gateOpqSeedsTG: any MTLComputePipelineState
        let dilateMask2DTG: any MTLComputePipelineState
        let dilateMask2DSparseTG: any MTLComputePipelineState
        let buildHUDInpaintMask: any MTLComputePipelineState
        let seedHUDInpaintL1: any MTLComputePipelineState
        let pullPushDownPair: any MTLComputePipelineState
        let pullPushDownPairTent: any MTLComputePipelineState
        let pullPushUpPair: any MTLComputePipelineState
        let finalizeHUDInpaintPair: any MTLComputePipelineState
        let stampPorterDuffAnchor: any MTLComputePipelineState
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
    /// static-HUD guards (retired to permanently enabled after live 4K acceptance).
    static let chromaticRescueEnabled = true

    /// Legacy `1280×720` adaptive fast-pan VT buffer size (kept for exact rollback when
    /// `PLAYGLIDE_ADAPTIVE_PAN_864P=0`).
    static let legacyAdaptiveFlowScaleSize = VideoSize(width: 1280, height: 720)
    /// Exact 16:9, 32-aligned `1536×864` adaptive fast-pan VT buffer size sitting cleanly above Apple VT's
    /// internal `<=1408×800` model-capacity cliff (`meanLap = 3.04` vs `2.24` at `720p`, `7.59 ms` vs `11.00 ms`
    /// at `1056p`).
    static let pan864pAdaptiveFlowScaleSize = VideoSize(width: 1536, height: 864)
    /// Promote adaptive fast-pan VT resolution from `1280×720` to `1536×864` (`PLAYGLIDE_ADAPTIVE_PAN_864P=0`
    /// restores exact legacy `1280×720` behavior for single-binary ABBA rollback).
    static let adaptivePan864pEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ADAPTIVE_PAN_864P"] != "0"
    static var adaptiveFlowScaleSize: VideoSize { resolvedAdaptiveFlowScaleSize() }

    static func resolvedAdaptiveFlowScaleSize(adaptivePan864p: Bool = adaptivePan864pEnabled) -> VideoSize {
        adaptivePan864p ? pan864pAdaptiveFlowScaleSize : legacyAdaptiveFlowScaleSize
    }
    /// On macOS 27+, align non-identity 1920x1080 VT interpolation buffers down to 32-aligned 1920x1056
    /// (`1920 % 32 == 0, 1056 % 32 == 0`) to eliminate Apple VT's 1080p vertical zero-padding green edge
    /// at the source (`badPx = 0`, ~1.5 ms faster on ANE, persisted in App Sandbox ANE cache at ~105 ms).
    /// Never applied on macOS 26 (requires exact 16:9) or identity 1080p capture.
    static let vtAligned1080Enabled = true
    static let alignedHD1080Size = VideoSize(width: 1920, height: 1056)
    /// Pre-VT temporal-persistent static HUD separation & Pull-Push pyramid inpainting (Burt & Adelson 1983 /
    /// Kraus & Strengert 2007) on `720p` fast-pan Adaptive Flow Scale pairs so Apple VT interpolates unobstructed
    /// world motion behind fixed HUD text/icons before native 4K HUD compositing.
    static let preVTHUDInpaintEnabled = true
    /// Batches dependent Pre-VT GPU downscale (`lowFrame` / `fastLowFrame`) and Pull-Push HUD inpainting
    /// (`inpaintLowPair`) into a single serial `MTLCommandBuffer` + `waitUntilCompleted()`.
    static let preVTBatchCommandEnabled = true
    var preVTBatchCommandOverride: Bool?
    var isPreVTBatchCommandEnabled: Bool { preVTBatchCommandOverride ?? Self.preVTBatchCommandEnabled }
    /// Runs `FastPanPreSwitch` directly on CPU-resident 4K `420v` frames before GPU work and collapses
    /// `4K -> 1056p` shrink + `1056p` Pre-VT HUD inpaint (and onset fast-pan pre-switch Path B) into
    /// a single `MTLCommandBuffer` + `waitUntilCompleted()` (`PLAYGLIDE_PREVT_FULL_BATCH=0` opts out).
    static let preVTFullBatchEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PREVT_FULL_BATCH"] != "0"
    var preVTFullBatchOverride: Bool?
    var isPreVTFullBatchEnabled: Bool { preVTFullBatchOverride ?? Self.preVTFullBatchEnabled }
    /// Shift-invariant 4x4 binomial/tent (`[1, 3, 3, 1]`) Pull-Push downsample filter for Pre-VT HUD
    /// inpainting (`PLAYGLIDE_PREVT_TENT_PULL=0` restores exact legacy 2x2 box pull for ABBA rollback).
    static let preVTTentPullEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PREVT_TENT_PULL"] != "0"
    var preVTTentPullOverride: Bool?
    var isPreVTTentPullEnabled: Bool { preVTTentPullOverride ?? Self.preVTTentPullEnabled }
    /// Single-stage direct `4K/1440p -> fastFlowScaleSize` GPU shrink for Adaptive Flow Scale,
    /// avoiding cascaded `4K -> 1056p -> 864p` double-resampling blur and serial dependency
    /// (`PLAYGLIDE_DIRECT_FAST_SHRINK=0` restores legacy `low1080 -> fastLow` shrink).
    static let directFastShrinkEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_DIRECT_FAST_SHRINK"] != "0"
    var directFastShrinkOverride: Bool?
    var isDirectFastShrinkEnabled: Bool { directFastShrinkOverride ?? Self.directFastShrinkEnabled }
    /// Phase 10 (`9d54621`) inline anchor symmetry & chroma `midDiff` check
    /// (`PLAYGLIDE_INLINE_ANCHOR_CHROMA=0` restores exact `v1.6.8` behavior).
    static let inlineAnchorChromaEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_INLINE_ANCHOR_CHROMA"] != "0"
    /// Bit-exact compute fast-paths for `updateHUDPersistMap` (calm early-out, drop redundant `lowAChroma`/
    /// `lowBChroma` reads, pre-`sqrt` gate) and `selectMotion` (pre-read `anchorMap` early-out skipping `lowBlur`);
    /// default ON (`PLAYGLIDE_COMPUTE_FASTPATH=0` restores exact baseline kernels for single-binary ABBA).
    static let computeFastPathEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_COMPUTE_FASTPATH"] != "0"
    /// Fixes `1080p 2×` (`identityLow`) `bilateralFlowRescue`, `exactPhaseActive`, JBU chroma, and chroma siting
    /// offsets in `previewHybridFragment`, `merge`, and `mergeNV12Out`; dead-code-eliminated on 4K `hd1080`.
    /// Default ON (`PLAYGLIDE_IDENTITY_LOW_FIX=0` restores exact legacy behavior for single-binary ABBA).
    static let identityLowFixEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_IDENTITY_LOW_FIX"] != "0"
    /// Runs `forwardLowFrame` (`1056p -> 528p`) inside the motion-estimation task after `recordBackward`
    /// releases the backward field, removing ~0.4 ms synchronous blocking on `FrameProcessor` without competing
    /// against backward ME (`PLAYGLIDE_ASYNC_FORWARD_LOW=0` restores synchronous preparation).
    static let asyncForwardLowEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ASYNC_FORWARD_LOW"] != "0"

    static func selectMotionFeatureFlags(inlineAnchorChroma: Bool) -> Int {
        inlineAnchorChroma ? 1_048_576 : 0
    }

    static func composeFeatureFlags(identityLowFix: Bool = false) -> Int {
        identityLowFix ? 1_048_576 : 0
    }

    static func resolvedForwardMotionSize(for motionSize: VideoSize) -> VideoSize {
        let halfForward =
            motionSize.width >= 1280 && motionSize.height >= 720
            && motionSize.width.isMultiple(of: 32) && motionSize.height.isMultiple(of: 4)
        return halfForward ? VideoSize(width: motionSize.width / 2, height: motionSize.height / 2) : motionSize
    }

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
    let fastFlowScaleSize: VideoSize
    let fastSession: VTFrameProcessor?
    let fastSourcePool: PixelBufferPool?
    var fastCleanSourcePool: PixelBufferPool?
    let fastSourceRequirements: [String: any Sendable]
    var lowCleanSourcePool: PixelBufferPool?
    let fastDestinationPool: PixelBufferPool?
    private let motionSession: VTMotionEstimationSession?
    private let forwardMotionSession: VTMotionEstimationSession?
    let motionSize: VideoSize
    let forwardMotionSize: VideoSize
    let selectSize: VideoSize
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let pipelines: HybridPipelines
    var shrinkLuma: any MTLComputePipelineState { pipelines.shrinkLuma }
    var shrinkChroma: any MTLComputePipelineState { pipelines.shrinkChroma }
    var mergeNV12: any MTLComputePipelineState { pipelines.mergeNV12 }
    var mergeBGRA: any MTLComputePipelineState { pipelines.mergeBGRA }
    var mergeDetailNV12: any MTLComputePipelineState { pipelines.mergeDetailNV12 }
    var mergeDetailBGRA: any MTLComputePipelineState { pipelines.mergeDetailBGRA }
    var mergeNV12Out: any MTLComputePipelineState { pipelines.mergeNV12Out }
    var mergeDetailNV12Out: any MTLComputePipelineState { pipelines.mergeDetailNV12Out }
    var mergeNV12Out2x: any MTLComputePipelineState { pipelines.mergeNV12Out2x }
    var mergeDetailNV12Out2x: any MTLComputePipelineState { pipelines.mergeDetailNV12Out2x }
    struct HUDInpaintPyramid {
        let size: VideoSize
        let opqZoneRaw: any MTLTexture
        let opqZoneSeed: any MTLTexture
        let opqZoneFinal: any MTLTexture
        let gradZoneRaw: any MTLTexture
        let maskRaw: any MTLTexture
        let maskDil: any MTLTexture
        let pyrA: [any MTLTexture]
        let pyrB: [any MTLTexture]
        let pushA: [any MTLTexture]
        let pushB: [any MTLTexture]
    }
    struct ActivePreVTCleanPair {
        let pairIDs: (ObjectIdentifier, ObjectIdentifier)
        let previous: CVReadOnlyPixelBuffer
        let current: CVReadOnlyPixelBuffer
        let dilatedMask: any MTLTexture
        let size: VideoSize
    }
    var motionDetailTexture: (any MTLTexture)?
    var motionAnchorTexture: (any MTLTexture)?
    var motionAnchorScratchTexture: (any MTLTexture)?
    var hudPersistTextures: [any MTLTexture] = []
    var hudPersistReadIndex = 0
    var hudPersistNeedsClear = true
    var hudPersistMovingFrames = 0
    var lastSceneMoving = false
    var lastPanMoving = false
    var lastPanCalmPairs = 0
    var shouldInpaintBaseLowForPan: Bool { lastPanMoving }
    var lastHUDPersistPairIDs: (ObjectIdentifier, ObjectIdentifier)?
    static let hudPersistMinAge: UInt32 = 8
    var hudInpaintPyramids: [VideoSize: HUDInpaintPyramid] = [:]
    var lastPreVTCleanPair: ActivePreVTCleanPair?
    var motionDetailPool: MotionDetailSlotPool?
    var precomputedMotionPoolExhaustions: Int { motionDetailPool?.exhaustionFallbacks ?? 0 }
    var precomputedMotionInUseCount: Int { motionDetailPool?.inUseCount ?? 0 }
    let cache: CVMetalTextureCache
    var textureCacheFlushCounter = 0
    let transfer: VTPixelTransferSession
    let sourceFormat: OSType
    let sourceRequirements: [String: any Sendable]
    var sourcePool: PixelBufferPool?
    var hasAllocatedSourcePool: Bool { sourcePool != nil }
    let requiredSourceRowAlignment: Int
    let motionSourcePool: PixelBufferPool?
    private let forwardSourcePool: PixelBufferPool?
    private let destinationPool: PixelBufferPool
    var outputPool: PixelBufferPool?
    var outputNV12Pool: PixelBufferPool?
    var hasAllocatedOutputPools: Bool { outputPool != nil || outputNV12Pool != nil }
    var lastPrecomputedHDRModeBits: Int = 0
    private final class ForwardPoolBox: @unchecked Sendable {
        let pool: PixelBufferPool
        init(pool: PixelBufferPool) { self.pool = pool }
    }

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

    var cachedLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    var cachedFastLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    var cachedMotionLow: [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)] = []
    var pendingLowCacheHits = 0
    var pendingLowCacheMisses = 0
    var pendingLowGPUWait: Double = 0
    var pendingLowGPUExecution: Double = 0
    var pendingLowCPUDuration: Double = 0
    var pendingFastLowGPUWait: Double = 0
    var pendingFastLowGPUExecution: Double = 0
    var pendingInpaintGPUWait: Double = 0
    var pendingInpaintGPUExecution: Double = 0
    private var pendingForwardShrinkCPU: Double = 0
    private let cachedForwardLow = ForwardLowCache()
    private(set) var lastMotionUsedReferenceHint = false
    private let motionEpochBox = EpochCounter()
    private let sessionsEnded = Atomic<Bool>(false)
    private var motionPairCounter: UInt64 = 0
    private var activeMotionHandle: MotionEstimationHandle?
    /// Tests turn this off to measure the upscaled VT midpoint alone.
    var restoresStaticPixels = true
    /// Exact 2:1 NV12 inputs (4K -> 1080p) shrink on the CPU with SIMD halving adds instead of waking
    /// the GPU for a separate Metal pass.
    var usesCPUDownscale = true
    /// Optional overrides for deterministic GPU tests without mutating process environment variables.
    var hdr10ReferencePQOverride: Bool?
    var preVTHUDInpaintOverride: Bool?
    var hudPersistMinAgeOverride: UInt32?
    var tripleExactPhaseOverride: Bool?
    var inlineAnchorChromaOverride: Bool?
    var computeFastPathOverride: Bool?
    var identityLowFixOverride: Bool?
    var asyncForwardLowOverride: Bool?
    var resolvedComputeFastPath: Bool { computeFastPathOverride ?? computeFastPathEnabled }
    var resolvedIdentityLowFix: Bool { identityLowFixOverride ?? Self.identityLowFixEnabled }
    var resolvedAsyncForwardLow: Bool { asyncForwardLowOverride ?? Self.asyncForwardLowEnabled }
    var effectiveSelectMotionFeatureFlags: Int {
        Self.selectMotionFeatureFlags(
            inlineAnchorChroma: inlineAnchorChromaOverride ?? Self.inlineAnchorChromaEnabled)
    }
    var effectiveComposeFeatureFlags: Int {
        Self.composeFeatureFlags(identityLowFix: resolvedIdentityLowFix)
    }
    /// Lock-free-friendly rolling tracker for asynchronous `precomputeMotionDetail` GPU completion lag
    /// (`commit -> completedHandler`), feeding `LivePresentationController` without blocking the producer.
    final class PrecomputeLatencyTracker: Sendable {
        private struct State: Sendable {
            var samples: [Double] = []
            var nextIndex = 0
        }
        private let state = Mutex(State())
        private let capacity = 32

        func record(seconds: Double) {
            guard seconds.isFinite, seconds > 0, seconds < 0.05 else { return }
            state.withLock { s in
                if s.samples.count < capacity {
                    s.samples.append(seconds)
                } else {
                    s.samples[s.nextIndex] = seconds
                    s.nextIndex = (s.nextIndex + 1) % capacity
                }
            }
        }

        func reset() {
            state.withLock {
                $0.samples.removeAll(keepingCapacity: true)
                $0.nextIndex = 0
            }
        }

        /// Returns rolling P75 completion time (clamped to `[0, 8 ms]`) once at least 4 samples are observed.
        var headroomSeconds: Double {
            state.withLock { s in
                guard s.samples.count >= 4 else { return 0 }
                let sorted = s.samples.sorted()
                let idx = min(sorted.count - 1, Int(ceil(Double(sorted.count) * 0.75)) - 1)
                return min(0.008, max(0, sorted[idx]))
            }
        }
    }

    let precomputeLatencyTracker = PrecomputeLatencyTracker()
    var precomputeGPUHeadroomSeconds: Double { precomputeLatencyTracker.headroomSeconds }
    let adaptiveScaleHDEnabled: Bool
    let windowMotionEstimationEnabled: Bool
    let highRefreshPacingEnabled: Bool
    let sixtyToOneTwentyEnabled: Bool
    let highRefreshSizingEnabled: Bool
    let computeFastPathEnabled: Bool

    /// Lazily sizes the precomputed motion-detail texture pool so multi-phase 3×/4× and 60→120 bursts
    /// never exhaust slots and fall back to inline `previewSelectMotion` on the 120 Hz display link,
    /// while keeping 30→60 2× strictly at 3 slots.
    static func motionDetailPoolCapacity(
        multiplier: Int,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled,
        sixtyToOneTwenty: Bool = false,
        highRefreshSizing: Bool = FrameMailbox.highRefreshSizingEnabled
    ) -> Int {
        guard highRefreshPacing else { return MotionDetailSlotPool.capacity }
        if multiplier >= 4 { return 8 }
        if multiplier >= 3 || (highRefreshSizing && sixtyToOneTwenty) { return 6 }
        return MotionDetailSlotPool.capacity
    }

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

    /// Extends `1056p/1080p ↔ 720p` Adaptive Flow Scale, `ceil(16×16)` `anchorMap`, and Pre-VT HUD separation
    /// to `1440p` / `1080p` (`PLAYGLIDE_ADAPTIVE_SCALE_HD=0` restores legacy 4K-only gating for single-binary ABBA).
    static let adaptiveScaleHDEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_ADAPTIVE_SCALE_HD"] != "0"

    /// Reuses already-generated `420v` `cachedLow` buffers to enable hardware bidirectional motion estimation
    /// and native high-frequency detail transfer on `32BGRA` window capture (`PLAYGLIDE_WINDOW_HYBRID_ME=0`
    /// restores legacy no-ME BGRA preview for single-binary ABBA).
    static let windowMotionEstimationEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_WINDOW_HYBRID_ME"] != "0"

    /// Aligns `selectMotion` and hybrid composition to the exact target phase (`1/3, 2/3`) for 3×
    /// interpolation by compensating Apple `VTLowLatencyFrameInterpolation`'s dyadic eighth quantization
    /// (`[0.375, 0.625]`), keeping 2× (`0.5`) and 4× (`0.25/0.5/0.75`) bit-exact (`PLAYGLIDE_TRIPLE_EXACT_PHASE=0`
    /// restores legacy uncompensated 3× blending for single-binary ABBA).
    static let tripleExactPhaseEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_TRIPLE_EXACT_PHASE"] != "0"

    /// Empirically verified dyadic eighth quantization (`k/8`, `k ∈ 1...7`) of Apple
    /// `VTLowLatencyFrameInterpolation`: `0.5 → 0.5`, `0.25/0.75 → 0.25/0.75`, `1/3 → 0.375`, `2/3 → 0.625`.
    static func vtActualLowLatencyPhase(for phase: Float) -> Float {
        let k = min(7, max(1, Int((Double(phase) * 8.0 + 0.5).rounded(.down))))
        return Float(k) * 0.125
    }

    /// True only when exact-phase correction is enabled and `phase` deviates from Apple VT's dyadic eighth grid
    /// (e.g. `3×` `[1/3, 2/3]` vs `[0.375, 0.625]`); always `false` for `2×` (`0.5`) and `4×` (`0.25/0.5/0.75`).
    static func needsExactPhaseCorrection(
        phase: Float, enabled: Bool = tripleExactPhaseEnabled
    ) -> Bool {
        guard enabled else { return false }
        return abs(phase - vtActualLowLatencyPhase(for: phase)) > 0.005
    }

    /// True when the input buffer pixel format is eligible for hardware motion estimation (always true for
    /// native `420v`, and true for `32BGRA` window capture when `windowMotionEnabled` is active).
    static func supportsMotionEstimationInput(
        pixelFormat: OSType, windowMotionEnabled: Bool = windowMotionEstimationEnabled
    ) -> Bool {
        if pixelFormat == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange { return true }
        return windowMotionEnabled && pixelFormat == kCVPixelFormatType_32BGRA
    }

    /// Adaptive `1080p/1056p ↔ 720p` Flow Scale + Pre-VT HUD separation applies to 16:9 `hd1080`
    /// capture inputs (`4K`, `1440p`, `1080p`) whose primary VT resolution is `1920×1056` or `1920×1080`
    /// (`multiplier == 2`, hardware ME enabled), keeping non-16:9 aspect ratios and `fast720` untouched.
    static func supportsAdaptiveFlowScale(
        input size: VideoSize, low: VideoSize, multiplier: Int, motionEnabled: Bool,
        hdEnabled: Bool = adaptiveScaleHDEnabled
    ) -> Bool {
        let sizeEligible =
            hdEnabled
            ? (size.width >= InputPreset.hd1080.size.width && size.height >= Self.alignedHD1080Size.height)
            : (size == InputPreset.uhd4K.size)
        return sizeEligible
            && low.width == InputPreset.hd1080.size.width
            && low.height >= Self.alignedHD1080Size.height
            && low.height <= InputPreset.hd1080.size.height
            && multiplier == 2
            && motionEnabled
    }

    /// Matches `VTMotionEstimationSession(.blockSize16x16)` macroblock grids (`ceil(w/16) × ceil(h/16)`),
    /// supporting both 16-aligned `1920×1056` (`120×66`) and `1920×1080` (`120×68`, native 1080p and macOS 26).
    static func supportsAnchorMap(
        activeSelectLow: VideoSize, selectSize: VideoSize, motionGridSize: VideoSize,
        hdEnabled: Bool = adaptiveScaleHDEnabled
    ) -> Bool {
        guard activeSelectLow == selectSize else { return false }
        if hdEnabled {
            return motionGridSize.width == (selectSize.width + 15) / 16
                && motionGridSize.height == (selectSize.height + 15) / 16
        }
        return selectSize.width == motionGridSize.width * 16
            && selectSize.height == motionGridSize.height * 16
    }

    /// Returns the chroma siting UV offset to apply when downscaling `low` directly to `720p`:
    /// zero for already-centered GPU/CPU downscaled `low` buffers (`4K` / `1440p`), or the native source's
    /// siting offset for zero-copy identity `1080p` (`input == low`) buffers.
    func fastLowChromaOffset(for frame: VideoFrame) -> SIMD2<Float> {
        guard input == low else { return .zero }
        let siting = frame.pixelBuffer.withUnsafeBuffer { PixelConverter.chromaSitingOffset(of: $0) } ?? .zero
        return siting / SIMD2(Float(low.width), Float(low.height))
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
        bidirectionalMotion: Bool = true,
        enablesMotionEstimation: Bool? = nil,
        adaptiveScaleHD: Bool = adaptiveScaleHDEnabled,
        windowMotionEstimation: Bool = windowMotionEstimationEnabled,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled,
        sixtyToOneTwenty: Bool = false,
        highRefreshSizing: Bool = FrameMailbox.highRefreshSizingEnabled,
        computeFastPath: Bool = HybridInterpolator.computeFastPathEnabled,
        identityLowFix: Bool? = nil,
        adaptivePan864p: Bool = HybridInterpolator.adaptivePan864pEnabled
    ) throws {
        self.adaptiveScaleHDEnabled = adaptiveScaleHD
        self.windowMotionEstimationEnabled = windowMotionEstimation
        self.highRefreshPacingEnabled = highRefreshPacing
        self.sixtyToOneTwentyEnabled = sixtyToOneTwenty
        self.highRefreshSizingEnabled = highRefreshSizing
        self.computeFastPathEnabled = computeFastPath
        self.identityLowFixOverride = identityLowFix
        self.fastFlowScaleSize = Self.resolvedAdaptiveFlowScaleSize(adaptivePan864p: adaptivePan864p)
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
        let upgradedLowMotion = low.height < 1024 && size.width == 3840 && size.height == 2160
        let motionSize = upgradedLowMotion ? VideoSize(width: size.width / 2, height: size.height / 2) : low
        let selectSize = upgradedLowMotion ? motionSize : low
        let forwardMotionSize = Self.resolvedForwardMotionSize(for: motionSize)
        self.motionSize = motionSize
        self.forwardMotionSize = forwardMotionSize
        self.selectSize = selectSize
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
            motionDetailTexture = nil
        } else {
            motionSession = nil
            forwardMotionSession = nil
            motionDetailTexture = nil
        }
        self.device = device
        self.queue = queue
        let resolvedPipelines = try Self.resolvePipelines(device: device, useCache: true)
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
        let motionRequirements =
            forwardMotionSize == motionSize
            ? Self.mergePixelBufferRequirements(
                motionSession?.sourcePixelBufferAttributes ?? [:],
                with: forwardMotionSession?.sourcePixelBufferAttributes)
            : (motionSession?.sourcePixelBufferAttributes ?? [:])
        let sourceRequirements =
            motionSize == low
            ? Self.mergePixelBufferRequirements(
                configuration.sourcePixelBufferAttributes, with: motionRequirements)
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
                size: motionSize, format: format, requirements: motionRequirements)
            : nil
        forwardSourcePool =
            forwardMotionSession != nil && forwardMotionSize != motionSize
            ? try PixelBufferPool(
                size: forwardMotionSize, format: format,
                requirements: forwardMotionSession?.sourcePixelBufferAttributes ?? [:])
            : nil
        destinationPool = try PixelBufferPool(
            size: low, format: format, requirements: configuration.destinationPixelBufferAttributes)
        if Self.supportsAdaptiveFlowScale(
            input: size, low: low, multiplier: clampedMultiplier, motionEnabled: motionEnabled,
            hdEnabled: adaptiveScaleHD),
            let fastConfig = VTLowLatencyFrameInterpolationConfiguration(
                frameWidth: fastFlowScaleSize.width,
                frameHeight: fastFlowScaleSize.height,
                numberOfInterpolatedFrames: 1),
            fastConfig.supportedPixelFormats.contains(format),
            let auxSourcePool = try? PixelBufferPool(
                size: fastFlowScaleSize, format: format,
                requirements: fastConfig.sourcePixelBufferAttributes),
            let auxDestPool = try? PixelBufferPool(
                size: fastFlowScaleSize, format: format,
                requirements: fastConfig.destinationPixelBufferAttributes)
        {
            let auxSession = VTFrameProcessor()
            if (try? auxSession.startSession(configuration: fastConfig)) != nil {
                fastSession = auxSession
                fastSourcePool = auxSourcePool
                fastSourceRequirements = fastConfig.sourcePixelBufferAttributes
                fastCleanSourcePool = nil
                fastDestinationPool = auxDestPool
            } else {
                fastSession = nil
                fastSourcePool = nil
                fastSourceRequirements = [:]
                fastCleanSourcePool = nil
                fastDestinationPool = nil
            }
        } else {
            fastSession = nil
            fastSourcePool = nil
            fastSourceRequirements = [:]
            fastCleanSourcePool = nil
            fastDestinationPool = nil
        }
        outputPool = nil
        outputNV12Pool = nil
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
        guard useCache else {
            return (try makePipelines(device: device), false)
        }
        return try pipelineCache.withLock { cache in
            if let cached = cache[device.registryID] {
                return (cached, true)
            }
            let compiled = try makePipelines(device: device)
            cache[device.registryID] = compiled
            return (compiled, false)
        }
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
        var specFlags = key.motionFlags
        var restoreStatic = key.restoresStatic
        var useAnchorMap = key.useAnchorMap
        constants.setConstantValue(&nv12, type: .bool, index: 0)
        constants.setConstantValue(&hasMotion, type: .bool, index: 1)
        constants.setConstantValue(&hasForwardMotion, type: .bool, index: 2)
        constants.setConstantValue(&exactTwoX, type: .bool, index: 3)
        constants.setConstantValue(&sampleMid, type: .bool, index: 4)
        constants.setConstantValue(&specFlags, type: .uint, index: 6)
        constants.setConstantValue(&restoreStatic, type: .bool, index: 7)
        constants.setConstantValue(&useAnchorMap, type: .bool, index: 8)
        var chromaticRescue = HybridInterpolator.chromaticRescueEnabled
        var computeFastPath = key.computeFastPath
        constants.setConstantValue(&chromaticRescue, type: .bool, index: 10)
        constants.setConstantValue(&computeFastPath, type: .bool, index: 11)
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
                "updateHUDPersistMap", "poolOpqZoneRaw4x", "poolGradZoneSparseTG4x",
                "gateOpqSeedsTG", "dilateMask2DTG", "dilateMask2DSparseTG",
                "buildHUDInpaintMask", "seedHUDInpaintL1",
                "stampPorterDuffAnchor", "pullPushDownPair", "pullPushDownPairTent", "pullPushUpPair",
                "finalizeHUDInpaintPair",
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
            var specFlags: UInt32 = 0
            var restoreStatic = true
            var useAnchorMap = false
            constants.setConstantValue(&nv12, type: .bool, index: 0)
            constants.setConstantValue(&hasMotion, type: .bool, index: 1)
            constants.setConstantValue(&hasForwardMotion, type: .bool, index: 2)
            constants.setConstantValue(&exactTwoX, type: .bool, index: 3)
            constants.setConstantValue(&sampleMid, type: .bool, index: 4)
            constants.setConstantValue(&specFlags, type: .uint, index: 6)
            constants.setConstantValue(&restoreStatic, type: .bool, index: 7)
            constants.setConstantValue(&useAnchorMap, type: .bool, index: 8)
            var chromaticRescue = HybridInterpolator.chromaticRescueEnabled
            var computeFastPath = false
            constants.setConstantValue(&chromaticRescue, type: .bool, index: 10)
            constants.setConstantValue(&computeFastPath, type: .bool, index: 11)
            let function = try library.makeFunction(name: name, constantValues: constants)
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = function
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
            return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        }
        func persistPipeline(fastPath: Bool) throws -> any MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var computeFastPath = fastPath
            constants.setConstantValue(&computeFastPath, type: .bool, index: 11)
            let function = try library.makeFunction(name: "updateHUDPersistMap", constantValues: constants)
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = function
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
            return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        }
        var prewarmedSelect: [SelectMotionSpecKey: any MTLComputePipelineState] = [:]
        let hdrModeBits = PreviewImageRenderer.hdr10ShaderModeBits(
            referencePQ: PreviewImageRenderer.hdr10ReferencePQEnabled)
        let featureFlags = Self.selectMotionFeatureFlags(inlineAnchorChroma: Self.inlineAnchorChromaEnabled)
        for hdrBits in [0, hdrModeBits] {
            for sampledMid in [false, true] {
                for preVTBit in [0, 32768] {
                    let flags = UInt32(hdrBits | preVTBit | featureFlags)
                    let key = SelectMotionSpecKey(
                        hasForwardMotion: true, sampleMid: sampledMid, useAnchorMap: true,
                        restoresStatic: true, motionFlags: flags, computeFastPath: Self.computeFastPathEnabled)
                    if let pso = try? makeSpecializedSelectMotionPipeline(
                        device: device, library: library, key: key)
                    {
                        prewarmedSelect[key] = pso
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
            buildStaticAnchorMap: try simpleCompute("buildStaticAnchorMap"),
            updateHUDPersistMap: try persistPipeline(fastPath: false),
            updateHUDPersistMapFast: try persistPipeline(fastPath: true),
            poolOpqZoneRaw4x: try simpleCompute("poolOpqZoneRaw4x"),
            poolGradZoneSparseTG4x: try simpleCompute("poolGradZoneSparseTG4x"),
            gateOpqSeedsTG: try simpleCompute("gateOpqSeedsTG"),
            dilateMask2DTG: try simpleCompute("dilateMask2DTG"),
            dilateMask2DSparseTG: try simpleCompute("dilateMask2DSparseTG"),
            buildHUDInpaintMask: try simpleCompute("buildHUDInpaintMask"),
            seedHUDInpaintL1: try simpleCompute("seedHUDInpaintL1"),
            pullPushDownPair: try simpleCompute("pullPushDownPair"),
            pullPushDownPairTent: try simpleCompute("pullPushDownPairTent"),
            pullPushUpPair: try simpleCompute("pullPushUpPair"),
            finalizeHUDInpaintPair: try simpleCompute("finalizeHUDInpaintPair"),
            stampPorterDuffAnchor: try simpleCompute("stampPorterDuffAnchor"),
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

    func resolveSourcePool() throws -> PixelBufferPool {
        if let existing = sourcePool { return existing }
        let pool = try PixelBufferPool(size: low, format: sourceFormat, requirements: sourceRequirements)
        sourcePool = pool
        return pool
    }

    func resolveOutputPool(nv12: Bool) throws -> PixelBufferPool {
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

    func resolveMotionDetailTexture() -> (any MTLTexture)? {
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

    func resolveMotionAnchorTexture() -> (any MTLTexture)? {
        if let existing = motionAnchorTexture { return existing }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: selectSize.width, height: selectSize.height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let created = device.makeTexture(descriptor: descriptor)
        motionAnchorTexture = created
        return created
    }

    func resolveMotionAnchorScratchTexture() -> (any MTLTexture)? {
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
    ) throws -> any MTLComputePipelineState {
        let key = SelectMotionSpecKey(
            hasForwardMotion: hasForwardMotion, sampleMid: sampleMid, useAnchorMap: useAnchorMap,
            restoresStatic: restoresStatic, motionFlags: UInt32(motionFlags),
            computeFastPath: resolvedComputeFastPath)
        if let cached = pipelines.specializedSelectMotion.lookup(key) {
            return cached
        }
        let compiled = try Self.makeSpecializedSelectMotionPipeline(
            device: device, library: pipelines.library, key: key)
        pipelines.specializedSelectMotion.insert(key, value: compiled)
        return compiled
    }

    func encodeSelectMotionPass(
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
        motionFlags: Int,
        anchorTarget: (any MTLTexture)? = nil,
        preVTHUDInpaintApplied: Bool = false,
        selectPairIDs: (ObjectIdentifier, ObjectIdentifier)? = nil,
        weights: inout SIMD4<Float>,
        motionParams: inout SIMD4<Float>
    ) throws -> [Any] {
        var retainedExtra: [Any] = []
        let exactAnchorGrid = Self.supportsAnchorMap(
            activeSelectLow: activeSelectLow, selectSize: selectSize,
            motionGridSize: VideoSize(width: motionTexture.width, height: motionTexture.height),
            hdEnabled: adaptiveScaleHDEnabled)
        let anchorTexture = exactAnchorGrid ? (anchorTarget ?? resolveMotionAnchorTexture()) : nil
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
            encoder.setComputePipelineState(pipelines.buildStaticAnchorMap)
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
                let persistPipeline =
                    resolvedComputeFastPath ? pipelines.updateHUDPersistMapFast : pipelines.updateHUDPersistMap
                encoder.setComputePipelineState(persistPipeline)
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
        let selectPipeline = try resolveSelectMotionPipeline(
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
        lastMotionUsedReferenceHint = false
        hudPersistNeedsClear = true
        hudPersistMovingFrames = 0
        lastSceneMoving = false
        lastPanMoving = false
        lastPanCalmPairs = 0
        lastHUDPersistPairIDs = nil
        lastPreVTCleanPair = nil
        motionDetailPool?.invalidateAll()
        precomputeLatencyTracker.reset()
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

    private func motionLowFrame(_ frame: VideoFrame) throws -> CVReadOnlyPixelBuffer? {
        guard let motionSourcePool else { return nil }
        if let hit = cachedMotionLow.first(where: { $0.source === frame.pixelBuffer }) { return hit.low }
        let output = try motionSourcePool.makeMutable()
        if !Self.shrinkNV12HalfOnCPU(
            from: frame.pixelBuffer, sourceSize: input, to: output, targetSize: motionSize)
        {
            guard windowMotionEstimationEnabled else { return nil }
            var status = noErr
            frame.pixelBuffer.withUnsafeBuffer { source in
                guard CVPixelBufferGetPixelFormatType(source) == kCVPixelFormatType_32BGRA else {
                    status = kCVReturnInvalidPixelFormat
                    return
                }
                output.withUnsafeBuffer { destination in
                    if PixelConverter.isHDR10PQ(source) {
                        PixelConverter.attachHDR10PQ(to: destination)
                    } else {
                        PixelConverter.attach709(to: destination)
                    }
                    status = VTPixelTransferSessionTransferImage(transfer, from: source, to: destination)
                }
            }
            guard status == noErr else { return nil }
        }
        let low = CVReadOnlyPixelBuffer(output)
        cachedMotionLow = Array((cachedMotionLow + [(frame.pixelBuffer, low)]).suffix(2))
        return low
    }

    private static func makeForwardLowFrame(
        from motionRef: CVReadOnlyPixelBuffer, key: CVReadOnlyPixelBuffer,
        pool: PixelBufferPool, cache: ForwardLowCache,
        sourceSize: VideoSize, targetSize: VideoSize
    ) -> (buffer: CVReadOnlyPixelBuffer, duration: Double)? {
        if let hit = cache.lookup(key) { return (hit, 0) }
        guard let output = try? pool.makeMutable() else { return nil }
        let shrinkStarted = mediaHostTime()
        guard
            Self.shrinkNV12HalfOnCPU(
                from: motionRef, sourceSize: sourceSize, to: output, targetSize: targetSize)
        else { return nil }
        let duration = max(0, mediaHostTime() - shrinkStarted)
        let low = CVReadOnlyPixelBuffer(output)
        cache.insert(key: key, value: low)
        return (low, duration)
    }

    /// Downscales the 1080p/720p motion reference 2:1 on CPU SIMD (~0.06 ms) for lightweight asymmetric
    /// forward occlusion estimation (~0.89 ms on the media engine at 960×540).
    private func forwardLowFrame(from motionRef: CVReadOnlyPixelBuffer, key: CVReadOnlyPixelBuffer) throws
        -> CVReadOnlyPixelBuffer?
    {
        guard let forwardSourcePool else { return motionRef }
        guard
            let built = Self.makeForwardLowFrame(
                from: motionRef, key: key, pool: forwardSourcePool, cache: cachedForwardLow,
                sourceSize: motionSize, targetSize: forwardMotionSize)
        else { return nil }
        pendingForwardShrinkCPU += built.duration
        return built.buffer
    }

    func canReuseIdentitySource(_ buffer: CVReadOnlyPixelBuffer) -> Bool {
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
    static func storeTwoSlotCache(
        _ cache: inout [(source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer)],
        source: CVReadOnlyPixelBuffer, low: CVReadOnlyPixelBuffer
    ) {
        if cache.count >= 2 {
            cache.removeFirst(cache.count - 1)
        }
        cache.append((source, low))
    }

    func lowFrame(_ frame: VideoFrame) throws -> CVReadOnlyPixelBuffer {
        if let hit = cachedLow.first(where: { $0.source === frame.pixelBuffer }) {
            pendingLowCacheHits += 1
            return hit.low
        }
        if canReuseIdentitySource(frame.pixelBuffer) {
            pendingLowCacheHits += 1
            let low = frame.pixelBuffer
            Self.storeTwoSlotCache(&cachedLow, source: frame.pixelBuffer, low: low)
            return low
        }
        pendingLowCacheMisses += 1
        let output = try resolveSourcePool().makeMutable()
        if usesCPUDownscale && input.width == low.width * 2 && input.height == low.height * 2 {
            let cpuStarted = mediaHostTime()
            if Self.shrinkNV12HalfOnCPU(
                from: frame.pixelBuffer, sourceSize: input, to: output, targetSize: low)
            {
                pendingLowCPUDuration += max(0, mediaHostTime() - cpuStarted)
                let low = CVReadOnlyPixelBuffer(output)
                Self.storeTwoSlotCache(&cachedLow, source: frame.pixelBuffer, low: low)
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
                    let encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent),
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
            Self.storeTwoSlotCache(&cachedLow, source: frame.pixelBuffer, low: low)
            return low
        }
        if input != low, let source = try reference(frame), let chroma = source.chroma {
            try output.withUnsafeBuffer { destination in
                PixelConverter.attach709(to: destination)
                let luma = try texture(destination, format: .r8Unorm, size: low, usage: .shaderWrite)
                let half = VideoSize(width: low.width / 2, height: low.height / 2)
                let lowChroma = try texture(destination, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
                guard let command = queue.makeCommandBuffer(),
                    let encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent),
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
        Self.storeTwoSlotCache(&cachedLow, source: frame.pixelBuffer, low: low)
        return low
    }

    /// Downscales to `fastFlowScaleSize` for Adaptive Flow Scale during fast camera pans, reading 4K/1440p
    /// directly in a single pass when `isDirectFastShrinkEnabled` (avoiding cascaded `4K -> 1056p -> 864p` blur),
    /// or from the cached 1080p NV12 reference when `PLAYGLIDE_DIRECT_FAST_SHRINK=0` / identity 1080p.
    func fastLowFrame(_ frame: VideoFrame, from low1080: CVReadOnlyPixelBuffer) throws -> CVReadOnlyPixelBuffer {
        guard let fastSourcePool else { return low1080 }
        if let hit = cachedFastLow.first(where: { $0.source === frame.pixelBuffer }) { return hit.low }
        let target = fastFlowScaleSize
        let directSrc: (source: Source, chroma: any MTLTexture)?
        if isDirectFastShrinkEnabled && input != low,
            let src = try? reference(frame), let chroma = src.chroma
        {
            directSrc = (src, chroma)
        } else {
            directSrc = nil
        }
        let lowPlanes = directSrc == nil ? try planes(low1080, size: low) : nil
        let output = try fastSourcePool.makeMutable()
        try output.withUnsafeBuffer { destination in
            PixelConverter.attach709(to: destination)
            let luma = try texture(destination, format: .r8Unorm, size: target, usage: .shaderWrite)
            let half = VideoSize(width: target.width / 2, height: target.height / 2)
            let lowChroma = try texture(destination, format: .rg8Unorm, size: half, plane: 1, usage: .shaderWrite)
            guard let command = queue.makeCommandBuffer(),
                let encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent),
                let lumaTexture = CVMetalTextureGetTexture(luma),
                let chromaTexture = CVMetalTextureGetTexture(lowChroma)
            else {
                throw PipelineError(AppText("无法编码自适应流尺度缩图", "Could not encode adaptive flow-scale downscaling."))
            }
            let srcLuma = directSrc?.source.image ?? lowPlanes!.luma
            let srcChroma = directSrc?.chroma ?? lowPlanes!.chroma
            encoder.setComputePipelineState(shrinkLuma)
            encoder.setTexture(srcLuma, index: 0)
            encoder.setTexture(lumaTexture, index: 1)
            encoder.dispatchThreads(
                MTLSize(width: target.width, height: target.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            encoder.setComputePipelineState(shrinkChroma)
            encoder.setTexture(srcChroma, index: 0)
            encoder.setTexture(chromaTexture, index: 1)
            var offset = directSrc?.source.offset ?? fastLowChromaOffset(for: frame)
            encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: half.width, height: half.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            encoder.endEncoding()
            let waitStarted = mediaHostTime()
            withExtendedLifetime((directSrc?.source, lowPlanes, luma, lowChroma)) {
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
        Self.storeTwoSlotCache(&cachedFastLow, source: frame.pixelBuffer, low: fastLow)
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

    final class ExclusiveMutableBuffer: @unchecked Sendable {
        var buffer: CVMutablePixelBuffer?
        init(_ buffer: consuming CVMutablePixelBuffer) { self.buffer = consume buffer }
        func take() -> CVMutablePixelBuffer? { buffer.take() }
    }

    /// Starts hardware motion estimation on the media engine so it can run concurrently with VT.
    /// Progressively exposes `B → A` (backward) as soon as ready and then `A → B` (forward when enabled;
    /// ~4.6 ms total at 1080p, hidden inside the ~12 ms VT pass). Supports native `420v` inputs and, when
    /// `windowMotionEstimationEnabled` is active, reuses `420v` `cachedLow` / `motionLow` buffers for `32BGRA`
    /// window capture inputs.
    func startMotionEstimation(previous: VideoFrame, current: VideoFrame) -> MotionEstimationHandle? {
        guard let motionSession else { return nil }
        func isSupportedMotionInput(_ buffer: CVReadOnlyPixelBuffer) -> (ok: Bool, is420v: Bool) {
            buffer.withUnsafeBuffer { pixel in
                let format = CVPixelBufferGetPixelFormatType(pixel)
                guard CVPixelBufferGetWidth(pixel) == input.width,
                    CVPixelBufferGetHeight(pixel) == input.height
                else { return (false, false) }
                let supported = Self.supportsMotionEstimationInput(
                    pixelFormat: format, windowMotionEnabled: windowMotionEstimationEnabled)
                return (supported, format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            }
        }
        let prevCheck = isSupportedMotionInput(previous.pixelBuffer)
        let currCheck = isSupportedMotionInput(current.pixelBuffer)
        guard prevCheck.ok, currCheck.ok else { return nil }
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
        } else if prevCheck.is420v && currCheck.is420v {
            refA = previous.pixelBuffer
            refB = current.pixelBuffer
        } else {
            return nil
        }
        let forwardSession = forwardMotionSession
        let asyncForward = resolvedAsyncForwardLow
        let fwdPoolBox = forwardSourcePool.map { ForwardPoolBox(pool: $0) }
        let fwdCache = cachedForwardLow
        let fwdSrcSize = motionSize
        let fwdDstSize = forwardMotionSize
        let fwdRefA =
            !asyncForward && forwardSession != nil
            ? (try? forwardLowFrame(from: refA, key: previous.pixelBuffer)) : nil
        let fwdRefB =
            !asyncForward && forwardSession != nil
            ? (try? forwardLowFrame(from: refB, key: current.pixelBuffer)) : nil
        let prevKey = previous.pixelBuffer
        let currKey = current.pixelBuffer
        let priorHandle = activeMotionHandle.flatMap { $0.isFinished ? nil : $0 }
        lastMotionUsedReferenceHint = true
        let backwardFlags: VTMotionEstimationSession.FrameFlags = .currentBufferWillBeNextReferenceBuffer
        let capturedEpochBox = motionEpochBox
        let capturedEpoch = motionEpochBox.current()
        motionPairCounter &+= 1
        let pairID = motionPairCounter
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
            guard let forwardSession else { return }
            let resolvedFwdA: CVReadOnlyPixelBuffer?
            let resolvedFwdB: CVReadOnlyPixelBuffer?
            if asyncForward {
                if let fwdPoolBox {
                    let builtA = Self.makeForwardLowFrame(
                        from: refA, key: prevKey, pool: fwdPoolBox.pool, cache: fwdCache,
                        sourceSize: fwdSrcSize, targetSize: fwdDstSize)
                    let builtB = Self.makeForwardLowFrame(
                        from: refB, key: currKey, pool: fwdPoolBox.pool, cache: fwdCache,
                        sourceSize: fwdSrcSize, targetSize: fwdDstSize)
                    resolvedFwdA = builtA?.buffer
                    resolvedFwdB = builtB?.buffer
                } else {
                    resolvedFwdA = refA
                    resolvedFwdB = refB
                }
            } else {
                resolvedFwdA = fwdRefA
                resolvedFwdB = fwdRefB
            }
            if let resolvedFwdA, let resolvedFwdB,
                let forward = try? await forwardSession.motion(
                    of: resolvedFwdA, comparedTo: resolvedFwdB, flags: []
                ).motionVector
            {
                guard capturedEpochBox.current() == capturedEpoch else { return }
                handle.recordForward(forward, finishedAt: mediaHostTime())
            }
        }
        activeMotionHandle = handle
        return handle
    }

    final class RetainedMotionInputs: @unchecked Sendable {
        let items: [Any]
        init(_ items: [Any]) { self.items = items }
    }

    /// Asynchronously encodes `selectMotion` into a bounded 3-slot private texture pool synced via `MTLSharedEvent`
    /// without blocking the caller or passing `CVMetalTexture` across threads. Returns `nil` if the pool is full
    /// or mapping fails so the preview pass falls back transparently to inline `previewSelectMotion`.
}
