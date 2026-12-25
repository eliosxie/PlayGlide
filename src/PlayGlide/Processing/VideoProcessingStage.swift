import Accelerate
import CoreImage
import CoreMedia
import CoreVideo
import Dispatch
import Foundation
import Metal
import MetalFX
import VideoToolbox

protocol VideoProcessingStage: Actor {
    func process(
        _ frame: VideoFrame, resetHistory: InterpolationReset, contentDuration: CMTime?, schedulingInterval: CMTime?,
        contentWork: Double, contentHitch: Bool, phaseSlipOffset: CMTime, expiredPhaseSlipOffset: CMTime,
        emit: @escaping @Sendable (PresentationFrame) -> Void) async throws
    func reconfigure(to settings: SessionDraft) async
    func reset() async
}

struct ProcessingPlan: Sendable, Equatable {
    let input: VideoSize
    let output: VideoSize
    let backend: ProcessingBackend
    let multiplier: Int
    let spatial: Bool

    static func make(size: VideoSize, settings: SessionDraft) throws -> ProcessingPlan {
        let adaptiveWindow = settings.source == .window && settings.windowResolution == .adaptive
        let nativeWindow = settings.source == .window && settings.windowResolution == .nativePixels
        let fits =
            size.width <= 3840 && size.height <= 2160
            || adaptiveWindow && size.width <= 2160 && size.height <= 3840
            || nativeWindow && size.width > 0 && size.height > 0 && max(size.width, size.height) <= 3840
                && size.pixels <= InputPreset.uhd4K.size.pixels
        guard size.width > 0, size.height > 0, fits else {
            throw PipelineError(
                AppText("输入分辨率无效或超出 4K 上限。", "The input resolution is invalid or exceeds the 4K limit."))
        }
        let output = settings.upscaling == .off ? size : settings.outputPreset.size(for: size)
        if settings.upscaling != .off {
            guard settings.outputPreset.canUpscale(from: size) else {
                throw PipelineError(
                    AppText(
                        "放大目标需大于输入且不超过 4K；原尺寸补帧请关闭超分",
                        "Choose an upscaling target larger than the input and no higher than 4K. Turn off upscaling to keep the source resolution."
                    ))
            }
            guard let device = MTLCreateSystemDefaultDevice(), MTLFXSpatialScalerDescriptor.supportsDevice(device)
            else {
                throw PipelineError(AppText("当前进程无法使用 MetalFX Spatial", "MetalFX Spatial is unavailable for this app."))
            }
        }
        let multiplier = settings.interpolation.rawValue
        if settings.backend == .opticalFlow && multiplier > 2 {
            throw PipelineError(
                AppText("光流原尺寸重建当前只验证2×，请选择30→60", "Native optical flow supports 2×. Select the 30 → 60 option."))
        }
        var backend = settings.backend
        if multiplier > 1 {
            let lowLatencyFits = HybridInterpolator.supportsLowLatencySize(
                size, interpolatedFrames: multiplier > 2 ? 2 : 1)
            if backend == .automatic {
                let fourK = size == InputPreset.uhd4K.size
                let fourKWindow = settings.source == .window && fourK
                if (adaptiveWindow || nativeWindow || fourKWindow) && multiplier == 2 {
                    backend = .opticalFlow
                } else if lowLatencyFits {
                    backend = .lowLatency
                } else if multiplier == 2 && size.width >= 64 && size.height >= 64 && size.width.isMultiple(of: 2)
                    && size.height.isMultiple(of: 2)
                {
                    backend = .opticalFlow
                } else {
                    backend = .frameRateConversion
                }
            }
            if backend == .lowLatency && !lowLatencyFits {
                throw PipelineError(
                    AppText(
                        "\(size) 超出本机 VT 低延迟输入范围；请选择自动或原尺寸 FRC",
                        "\(size) exceeds the input limit for VideoToolbox Low Latency on this Mac. Choose Automatic or Native FRC."
                    ))
            }
            if backend == .frameRateConversion && !VTFrameRateConversionConfiguration.isSupported {
                throw PipelineError(
                    AppText("本机不支持普通 VT 帧率转换", "This Mac does not support VideoToolbox frame rate conversion."))
            }
        }
        return ProcessingPlan(
            input: size, output: output, backend: backend,
            multiplier: multiplier, spatial: settings.upscaling == .metalFXSpatial)
    }
    var title: AppText {
        let effect: AppText
        if multiplier == 1 {
            effect = AppText("直通", "Passthrough")
        } else if backend == .opticalFlow {
            effect = AppText("原尺寸光流补帧 2×", "Native Optical Flow 2×")
        } else if backend == .lowLatency {
            effect = AppText("VT 低延迟 \(multiplier)×", "VideoToolbox Low Latency \(multiplier)×")
        } else {
            effect = AppText("VideoToolbox 原尺寸补帧 \(multiplier)×", "VideoToolbox Native Interpolation \(multiplier)×")
        }
        return spatial ? AppText("\(effect.chinese) → MetalFX Spatial", "\(effect.english) → MetalFX Spatial") : effect
    }
}

actor FrameProcessor: VideoProcessingStage {
    /// Enable `HybridInterpolator` for <=1080p 2× inputs (`⌘1` 1:1 zero-copy hybrid + `⌘2` 720p ANE SRAM fast path).
    static let hybrid1080pEnabled = true

    /// Opt-in 60→120 (2×) interpolation on 60 Hz capture formats (`PLAYGLIDE_60_TO_120_ON_60HZ=1`);
    /// default keeps 30↔60 dynamic 1× menu passthrough on 60 Hz formats while 120 Hz capture formats
    /// (1440p120 / 1080p120) run 60→120 and 40→120 automatically.
    static let sixtyToOneTwentyOnSixtyHzEnabled = SixtyToOneTwentyPolicy.envOverride == true

    static func supportsWindowHybrid(
        size: VideoSize, settings: SessionDraft,
        windowHybridAllowed: Bool = true
    ) -> Bool {
        windowHybridAllowed && settings.source == .window && settings.backend == .automatic
            && settings.interpolation == .double && size.width >= 64 && size.height >= 64
            && size.width.isMultiple(of: 2) && size.height.isMultiple(of: 2)
    }

    static func supportsLowLatencyHybrid(
        size: VideoSize, settings: SessionDraft,
        hybrid1080pAllowed: Bool = FrameProcessor.hybrid1080pEnabled,
        windowHybridAllowed: Bool = true
    ) -> Bool {
        hybrid1080pAllowed && settings.backend == .automatic && settings.interpolation == .double
            && size.width >= 64 && size.height >= 64 && size.width.isMultiple(of: 2)
            && size.height.isMultiple(of: 2)
            && (settings.source != .window
                || supportsWindowHybrid(size: size, settings: settings, windowHybridAllowed: windowHybridAllowed))
    }

    static func usesHybridHighRefresh(
        size: VideoSize, plan: ProcessingPlan, settings: SessionDraft,
        hybridAllowed: Bool = true,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled
    ) -> Bool {
        guard plan.multiplier == 3 || plan.multiplier == 4, hybridAllowed,
            settings.backend == .automatic, settings.source != .window
        else { return false }
        if plan.backend == .frameRateConversion
            && (size == InputPreset.uhd4K.size || size == InputPreset.qhd1440.size)
        {
            return true
        }
        return highRefreshPacing
            && (plan.backend == .lowLatency || plan.backend == .frameRateConversion)
            && size.width >= InputPreset.hd1080.size.width && size.height > 720
            && size.width.isMultiple(of: 2) && size.height.isMultiple(of: 2)
    }

    static let videoProcessingErrorDomain = "com.apple.VideoProcessing"
    static let videoProcessingNotInitializedCode = -12911
    static let hybridLowFallbackHeight = 720

    enum HybridVTStreamInjectionResult: Sendable {
        /// Run the real VideoToolbox frame processor output stream.
        case passthrough
        /// Fail immediately when consuming the first output (mirrors M5 / macOS 26.6.2 `-12911`).
        case failImmediately(any Error)
        /// Deliver `count` outputs from the real VT session before throwing `error`.
        case failAfterDelivering(count: Int, error: any Error)
    }

    typealias HybridVTStreamObserver = @Sendable (VideoSize) -> HybridVTStreamInjectionResult

    struct ErrorChainEntry: Sendable, Equatable {
        let domain: String
        let code: Int
        let description: String
    }

    /// Walks an error and its `NSUnderlyingErrorKey` / `NSMultipleUnderlyingErrorsKey` chain
    /// (bounded and cycle-safe) for diagnostic logging and strict domain+code matching.
    static func errorChainEntries(_ error: any Error, maxDepth: Int = 8) -> [ErrorChainEntry] {
        var result: [ErrorChainEntry] = []
        var visited: Set<ObjectIdentifier> = []
        var stack: [(NSError, Int)] = [(error as NSError, 0)]
        while let (current, depth) = stack.popLast() {
            let id = ObjectIdentifier(current)
            guard depth < maxDepth, visited.insert(id).inserted else { continue }
            result.append(
                ErrorChainEntry(
                    domain: current.domain, code: current.code, description: current.localizedDescription))
            var nextErrors: [NSError] = []
            if let multiple = current.userInfo[NSMultipleUnderlyingErrorsKey] as? [NSError] {
                nextErrors.append(contentsOf: multiple)
            } else if let multipleAny = current.userInfo[NSMultipleUnderlyingErrorsKey] as? [any Error] {
                nextErrors.append(contentsOf: multipleAny.map { $0 as NSError })
            }
            if let underlying = current.userInfo[NSUnderlyingErrorKey] as? NSError {
                nextErrors.append(underlying)
            } else if let underlyingAny = current.userInfo[NSUnderlyingErrorKey] as? any Error {
                nextErrors.append(underlyingAny as NSError)
            }
            for child in nextErrors.reversed() {
                stack.append((child, depth + 1))
            }
        }
        return result
    }

    static func formatErrorChain(_ error: any Error) -> String {
        errorChainEntries(error)
            .map { "\($0.domain):\($0.code) (\($0.description))" }
            .joined(separator: " -> ")
    }

    /// Matches errors that indicate VideoToolbox low-latency interpolation failed to initialize or
    /// process the configured high internal resolution (`com.apple.VideoProcessing` `-12911` anywhere
    /// in the underlying error chain, or `VTFrameProcessorErrorDomain` unsupported resolution /
    /// initialization failure per `VTFrameProcessorErrors.h:31,41`). Excludes `CancellationError`
    /// and same-code errors from unrelated domains (e.g. `VTErrors.h:40` decoder `-12911`).
    static func isHybridLowFallbackError(_ error: any Error) -> Bool {
        guard !(error is CancellationError) else { return false }
        let entries = errorChainEntries(error)
        return entries.contains { entry in
            if entry.domain == videoProcessingErrorDomain && entry.code == videoProcessingNotInitializedCode {
                return true
            }
            if entry.domain == VTFrameProcessorErrorDomain
                && (entry.code == VTFrameProcessorError.unsupportedResolution.rawValue
                    || entry.code == VTFrameProcessorError.initializationFailed.rawValue)
            {
                return true
            }
            return false
        }
    }

    private var settings: SessionDraft
    private let generation: UUID
    private let mailbox: FrameMailbox
    nonisolated let usesUserInteractiveQueue: Bool
    private let executorQueue: DispatchSerialQueue
    private let preferFlowTextureViews: Bool
    private let preservesFlowHDR10: Bool
    private let allow120HzCapture: Bool
    private let windowHybridAllowed: Bool
    private let windowMotionEstimationAllowed: Bool
    private let hybrid1080pAllowed: Bool
    private let boundedMotionWaitEnabled: Bool
    private let preserveContinuousClockEnabled: Bool
    private let spatialHotToggleEnabled: Bool
    private let zeroCopyVTInputEnabled: Bool
    private let adaptiveFlowScalePreSwitchEnabled: Bool
    private let highRefreshPacingEnabled: Bool
    private let formatIs120Hz: Bool
    private let highRefreshSizingEnabled: Bool
    private let thermalSoftDownshiftEnabled: Bool
    private let thermalMonitor: ThermalStateMonitor?
    private let thermalStateProvider: @Sendable () -> ProcessInfo.ThermalState
    private var usesStableWindowCadence: Bool
    private var plan: ProcessingPlan?
    private var processor: VTFrameProcessor?
    private var flowInterpolator: FlowInterpolator?
    /// Automatic 1440p/4K 2×: native originals with VT midpoints from downscaled copies. Chosen over
    /// Vision flow on 2026-11-21 for straighter edges, no ghosting and steadier readiness; an explicit
    /// optical-flow backend or `PLAYGLIDE_HYBRID_VT=0` keeps the flow path.
    private var hybrid: HybridInterpolator?
    private static let hybridVTEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_VT"] != "0"
    /// Skips redundant ANE VT + Pre-VT HUD inpainting while `FastPanGuard` is already active and
    /// `LivePresentationController` has learned its full-scale readiness floor, running `bwd/fwd` ME
    /// (~4 ms) first and falling straight through to VT only on the calm exit pair.
    /// `PLAYGLIDE_FAST_PAN_SKIP_VT=0` restores legacy always-run-VT behavior.
    static let fastPanSkipVTEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_FAST_PAN_SKIP_VT"] != "0"
    private let fastPanSkipVT: Bool
    private let hybridAllowed = hybridVTEnabled
    private let dynamicCadenceCapEnabled = true
    private let interactiveSixtyGuardEnabled = true
    private var sourcePool: PixelBufferPool?
    private var sourceRowAlignment = 1
    private var destinationPool: PixelBufferPool?
    private var readOnlyOutputPool: PixelBufferPool?
    private let converter = PixelConverter()
    private var consecutiveTransientVTErrors = 0
    private var hybridLowHeightFallback: Int?
    private var hybridLowFallbackFromSize: VideoSize?
    private var hybridLowFallbackCount = 0
    private var hasDeliveredHybridMidpoint = false
    private let hybridVTStreamObserver: HybridVTStreamObserver?
    private var previous: (converted: VideoFrame?, original: VideoFrame)?
    private var submittedPair = false
    private var inFlight: Task<Void, Error>?
    private var resetting = false
    private var presentation = LivePresentationController()
    private var activePair: LivePairTiming?
    private var fastPanGuard = FastPanGuard()
    private var fastPanGuardWasActive = false
    private var adaptiveFlowScale = AdaptiveFlowScaleController()
    private var thermalOverload = ThermalOverloadController()
    private let fastPanPreSwitch = FastPanPreSwitchEstimator()
    private var activePairUsedFastFlowScale = false
    private var activePairUsedPanFastScale = false
    private var activePairUsedFastPanVTSkip = false

    private var isFastPanGuardEnabled: Bool {
        FastPanGuardPolicy.isEnabled(for: settings)
    }

    nonisolated var unownedExecutor: UnownedSerialExecutor {
        executorQueue.asUnownedSerialExecutor()
    }

    func activeQoSClass() -> qos_class_t { qos_class_self() }
    var activePlan: ProcessingPlan? { plan }
    var activeHybridLowSize: VideoSize? { hybrid?.low }
    var activeHybridLowFallbackCount: Int { hybridLowFallbackCount }
    var activeBackendObjectID: ObjectIdentifier? {
        if let hybrid { return ObjectIdentifier(hybrid) }
        if let flowInterpolator { return ObjectIdentifier(flowInterpolator) }
        if let processor { return ObjectIdentifier(processor) }
        return nil
    }

    init(
        settings: SessionDraft, generation: UUID, mailbox: FrameMailbox, preferFlowTextureViews: Bool = true,
        useUserInteractiveQueue: Bool = true,
        preservesFlowHDR10: Bool = true,
        allow120HzCapture: Bool = true,
        windowHybridAllowed: Bool = true,
        windowMotionEstimationAllowed: Bool = HybridInterpolator.windowMotionEstimationEnabled,
        hybrid1080pAllowed: Bool = FrameProcessor.hybrid1080pEnabled,
        boundedMotionWaitEnabled: Bool = true,
        preserveContinuousClockEnabled: Bool = true,
        spatialHotToggleEnabled: Bool = true,
        zeroCopyVTInputEnabled: Bool = true,
        adaptiveFlowScalePreSwitchEnabled: Bool = true,
        highRefreshPacingEnabled: Bool = LivePresentationController.highRefreshPacingEnabled,
        formatIs120Hz: Bool = false,
        highRefreshSizingEnabled: Bool = FrameMailbox.highRefreshSizingEnabled,
        thermalSoftDownshiftEnabled: Bool = ThermalOverloadController.isEnabled,
        fastPanSkipVT: Bool = FrameProcessor.fastPanSkipVTEnabled,
        thermalStateProvider: (@Sendable () -> ProcessInfo.ThermalState)? = nil,
        hybridVTStreamObserver: HybridVTStreamObserver? = nil
    ) {
        self.settings = settings
        self.generation = generation
        self.mailbox = mailbox
        self.usesUserInteractiveQueue = useUserInteractiveQueue
        self.executorQueue = DispatchSerialQueue(
            label: "PlayGlide.frame.processor",
            qos: useUserInteractiveQueue ? .userInteractive : .unspecified)
        self.preferFlowTextureViews = preferFlowTextureViews
        self.preservesFlowHDR10 = preservesFlowHDR10
        self.allow120HzCapture = allow120HzCapture
        self.windowHybridAllowed = windowHybridAllowed
        self.windowMotionEstimationAllowed = windowMotionEstimationAllowed
        self.hybrid1080pAllowed = hybrid1080pAllowed
        self.boundedMotionWaitEnabled = boundedMotionWaitEnabled
        self.preserveContinuousClockEnabled = preserveContinuousClockEnabled
        self.spatialHotToggleEnabled = spatialHotToggleEnabled
        self.zeroCopyVTInputEnabled = zeroCopyVTInputEnabled
        self.adaptiveFlowScalePreSwitchEnabled = adaptiveFlowScalePreSwitchEnabled
        self.highRefreshPacingEnabled = highRefreshPacingEnabled
        self.formatIs120Hz = formatIs120Hz
        self.highRefreshSizingEnabled = highRefreshSizingEnabled
        self.thermalSoftDownshiftEnabled = thermalSoftDownshiftEnabled
        self.fastPanSkipVT = fastPanSkipVT
        if let thermalStateProvider {
            self.thermalMonitor = nil
            self.thermalStateProvider = thermalStateProvider
        } else {
            let monitor = ThermalStateMonitor()
            self.thermalMonitor = monitor
            self.thermalStateProvider = { monitor.state }
        }
        self.hybridVTStreamObserver = hybridVTStreamObserver
        self.presentation = LivePresentationController(highRefreshPacing: highRefreshPacingEnabled)
        usesStableWindowCadence = settings.usesStableWindowCadence
    }

    func preconfigure(size: VideoSize, transportDuration: CMTime? = nil) {
        guard plan?.input != size else { return }
        try? configure(size: size, transportDuration: transportDuration)
    }

    private func configure(size: VideoSize, transportDuration: CMTime? = nil) throws {
        presentation = LivePresentationController(highRefreshPacing: highRefreshPacingEnabled)
        processor?.endSession()
        processor = nil
        previous = nil
        submittedPair = false
        fastPanGuard.reset()
        fastPanGuardWasActive = false
        adaptiveFlowScale.reset()
        thermalOverload.reset()
        fastPanPreSwitch.reset()
        let plan = try ProcessingPlan.make(size: size, settings: settings)
        self.plan = plan
        mailbox.mutate(generation) {
            $0.backend = AppText("准备：\(plan.title.chinese)", "Preparing: \(plan.title.english)")
            $0.opticalFlowLatencies = OpticalFlowLatencies()
        }
        flowInterpolator = nil
        hybrid?.endSessions()
        hybrid = nil
        sourcePool = nil
        destinationPool = nil
        readOnlyOutputPool = nil
        let windowHybrid2x = Self.supportsWindowHybrid(
            size: size, settings: settings, windowHybridAllowed: windowHybridAllowed)
        let lowLatencyHybrid2x =
            plan.backend == .lowLatency
            && Self.supportsLowLatencyHybrid(
                size: size, settings: settings, hybrid1080pAllowed: hybrid1080pAllowed,
                windowHybridAllowed: windowHybridAllowed)
        let hybrid2x =
            (plan.backend == .opticalFlow || lowLatencyHybrid2x) && plan.multiplier == 2 && hybridAllowed
            && settings.backend == .automatic && (settings.source != .window || windowHybrid2x)
        let hybridHighRefresh = Self.usesHybridHighRefresh(
            size: size, plan: plan, settings: settings, hybridAllowed: hybridAllowed,
            highRefreshPacing: highRefreshPacingEnabled)
        // Tall windows can pass VT's size limits and still fail during frame processing.
        let requestedHybridHeight = settings.hybridQuality.maxLowHeight ?? (settings.source == .window ? 1080 : nil)
        let hybridHeight: Int? =
            if let fallbackHeight = hybridLowHeightFallback {
                requestedHybridHeight.map { min($0, fallbackHeight) } ?? fallbackHeight
            } else {
                requestedHybridHeight
            }
        let transportIs120Hz =
            formatIs120Hz || (transportDuration.map { ContentCadence.isOneTwentyHzTransport($0.seconds) } ?? false)
        let sixtyToOneTwenty =
            highRefreshSizingEnabled && highRefreshPacingEnabled
            && SixtyToOneTwentyPolicy.targetsHighRefresh(
                settings: settings, inputSize: size, transportIs120Hz: transportIs120Hz,
                allow120HzCapture: allow120HzCapture)
        let cappedMaxHeight: Int? = (plan.multiplier >= 3 || sixtyToOneTwenty) ? 720 : hybridHeight
        let allowIdentityLow = hybrid1080pAllowed && plan.multiplier == 2 && !sixtyToOneTwenty
        if hybrid2x || hybridHighRefresh,
            let baseLow = HybridInterpolator.lowSize(
                for: size, maxHeight: cappedMaxHeight,
                allowIdentity: allowIdentityLow)
        {
            let preferredLow = HybridInterpolator.preferredVTLowSize(for: size, baseLow: baseLow)
            let candidates = preferredLow == baseLow ? [baseLow] : [preferredLow, baseLow]
            let enablesME =
                settings.source == .window
                ? (windowMotionEstimationAllowed && HybridInterpolator.DetailMode.configured.usesMotion)
                : HybridInterpolator.DetailMode.configured.usesMotion
            var lastError: (any Error)?
            for low in candidates {
                do {
                    let hybrid = try HybridInterpolator(
                        size: size, low: low, multiplier: plan.multiplier, enablesMotionEstimation: enablesME,
                        windowMotionEstimation: windowMotionEstimationAllowed,
                        highRefreshPacing: highRefreshPacingEnabled,
                        sixtyToOneTwenty: sixtyToOneTwenty,
                        highRefreshSizing: highRefreshSizingEnabled)
                    hybrid.hdr10ReferencePQOverride = settings.hdrDisplayStyle == .reference ? true : nil
                    self.hybrid = hybrid
                    let fallbackFrom = hybridLowFallbackFromSize
                    let fallbackCount = hybridLowFallbackCount
                    mailbox.mutate(generation) {
                        $0.hybridLowFallbackCount = fallbackCount
                        if let fallbackFrom, hybrid.low.height < fallbackFrom.height {
                            $0.backend = AppText(
                                "原尺寸原帧 + VT \(hybrid.low) 中间帧 \(plan.multiplier)×（\(fallbackFrom) 已自动降级）",
                                "Native originals + VT \(hybrid.low) interpolated frames \(plan.multiplier)×"
                                    + " (auto-fallback from \(fallbackFrom))")
                        } else {
                            $0.backend = AppText(
                                "原尺寸原帧 + VT \(hybrid.low) 中间帧 \(plan.multiplier)×",
                                "Native originals + VT \(hybrid.low) interpolated frames \(plan.multiplier)×")
                        }
                    }
                    return
                } catch {
                    lastError = error
                }
            }
            if let lastError, hybridLowHeightFallback != nil {
                let chain = Self.formatErrorChain(lastError)
                let failedFrom = hybridLowFallbackFromSize?.description ?? "1080p"
                throw PipelineError(
                    AppText(
                        "\(failedFrom) 与自动降级 720p 的 VideoToolbox 低延迟插帧均初始化失败（\(chain)）；请切换其他插帧后端或关闭补帧",
                        "VideoToolbox low-latency interpolation failed at both \(failedFrom)"
                            + " and the automatic 720p fallback (\(chain))."
                            + " Switch to another interpolation backend or turn interpolation off."))
            }
            // Gracefully fall back if an exotic aspect ratio is rejected by VT.
            if let lastError, !windowHybrid2x && !lowLatencyHybrid2x { throw lastError }
        }
        if plan.backend == .opticalFlow && plan.multiplier == 2 {
            try configureOpticalFlow(size: size)
            return
        }
        guard plan.multiplier > 1 else {
            mailbox.mutate(generation) { $0.backend = plan.title }
            return
        }
        let configuration: any VTFrameProcessorConfiguration
        let sourceAttributes: [String: any Sendable]
        let destinationAttributes: [String: any Sendable]
        let format: OSType
        if plan.backend == .lowLatency {
            // 2 selects the three available quarter phases; it does not mean 2x output.
            guard
                let config = VTLowLatencyFrameInterpolationConfiguration(
                    frameWidth: size.width, frameHeight: size.height,
                    numberOfInterpolatedFrames: plan.multiplier > 2 ? 2 : 1)
            else {
                throw PipelineError(
                    AppText(
                        "低延迟补帧配置创建失败：\(size)，\(plan.multiplier)×",
                        "Could not configure low-latency interpolation: \(size), \(plan.multiplier)×."))
            }
            guard let pixelFormat = config.supportedPixelFormats.first else {
                throw PipelineError(AppText("处理器没有可用像素格式", "The frame processor has no available pixel formats."))
            }
            configuration = config
            sourceAttributes = config.sourcePixelBufferAttributes
            destinationAttributes = config.destinationPixelBufferAttributes
            format = pixelFormat
        } else {
            guard
                let config = VTFrameRateConversionConfiguration(
                    frameWidth: size.width, frameHeight: size.height, usePrecomputedFlow: false,
                    qualityPrioritization: .normal, revision: VTFrameRateConversionConfiguration.defaultRevision),
                let pixelFormat = config.supportedPixelFormats.first
            else {
                throw PipelineError(
                    AppText("原尺寸帧率转换配置创建失败：\(size)", "Could not configure native frame rate conversion: \(size)."))
            }
            configuration = config
            sourceAttributes = config.sourcePixelBufferAttributes
            destinationAttributes = config.destinationPixelBufferAttributes
            format = pixelFormat
        }
        sourcePool = try PixelBufferPool(size: size, format: format, requirements: sourceAttributes)
        sourceRowAlignment = max(
            1, (sourceAttributes[kCVPixelBufferBytesPerRowAlignmentKey as String] as? NSNumber)?.intValue ?? 1)
        destinationPool = try PixelBufferPool(size: size, format: format, requirements: destinationAttributes)
        readOnlyOutputPool =
            plan.backend == .frameRateConversion
            ? try PixelBufferPool(size: size, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) : nil
        let session = VTFrameProcessor()
        try session.startSession(configuration: configuration)
        processor = session
        mailbox.mutate(generation) { $0.backend = plan.title }
    }

    private func configureOpticalFlow(size: VideoSize) throws {
        let flow = try FlowInterpolator(
            size: size, preferFlowTextureViews: preferFlowTextureViews, preservesHDR10: preservesFlowHDR10)
        flow.hdr10ReferencePQOverride = settings.hdrDisplayStyle == .reference ? true : nil
        flowInterpolator = flow
        mailbox.mutate(generation) {
            $0.backend = AppText(
                "原尺寸光流补帧 2×（运动估计 \(flow.work)）",
                "Native Optical Flow 2× (motion estimation \(flow.work))")
        }
    }

    func process(
        _ frame: VideoFrame, resetHistory: InterpolationReset, contentDuration: CMTime? = nil,
        schedulingInterval: CMTime? = nil, contentWork: Double = 0, contentHitch: Bool = false,
        phaseSlipOffset: CMTime = .zero, expiredPhaseSlipOffset: CMTime = .zero,
        emit: @escaping @Sendable (PresentationFrame) -> Void
    ) async throws {
        guard inFlight == nil, !resetting else {
            throw PipelineError(AppText("处理器正在排空在途任务", "The frame processor is draining pending work."))
        }
        // VT's sequence cancellation can finish before its native callback has retired.
        // An unstructured task does not inherit the caller's cancellation: retain/drain
        // the complete SDK operation before endSession or releasing its buffers.
        let request = Task {
            try await self.processFrame(
                frame, resetHistory: resetHistory, contentDuration: contentDuration,
                schedulingInterval: schedulingInterval, contentWork: contentWork, contentHitch: contentHitch,
                phaseSlipOffset: phaseSlipOffset, expiredPhaseSlipOffset: expiredPhaseSlipOffset, emit: emit)
        }
        inFlight = request
        do {
            try await request.value
            inFlight = nil
            try Task.checkCancellation()
        } catch {
            inFlight = nil
            throw error
        }
    }

    private func processFrame(
        _ frame: VideoFrame, resetHistory: InterpolationReset, contentDuration: CMTime?, schedulingInterval: CMTime?,
        contentWork: Double, contentHitch: Bool, phaseSlipOffset: CMTime, expiredPhaseSlipOffset: CMTime,
        emit downstream: @escaping @Sendable (PresentationFrame) -> Void
    ) async throws {
        let started = mediaHostTime()
        let pacedTime =
            phaseSlipOffset.isNumeric && CMTimeCompare(phaseSlipOffset, .zero) != 0
            ? CMTimeSubtract(frame.presentationTime, phaseSlipOffset) : frame.presentationTime
        let frame =
            CMTimeCompare(pacedTime, frame.presentationTime) == 0
            ? frame : frame.timed(at: pacedTime, duration: frame.duration)
        let ingressDropsAtStart = settings.interpolation == .off ? 0 : mailbox.ingressDropCount(generation)
        // Recovery probes exercise real native processing but publish only their current endpoint.
        let emit: @Sendable (PresentationFrame) -> Void = { output in
            if !output.generated || output.timing?.pair.probe != true { downstream(output) }
        }
        activePair = nil
        activePairUsedFastFlowScale = false
        activePairUsedPanFastScale = false
        activePairUsedFastPanVTSkip = false
        var completed = false
        defer {
            if completed, let pair = activePair {
                let now = mediaHostTime()
                let execution = now - started + contentWork
                let inputDropped =
                    pair.evaluate && !pair.probe && execution >= LivePresentationController.minimumSevereExecution
                    && mailbox.ingressDropCount(generation) > ingressDropsAtStart
                presentation.complete(
                    pair, requiredDelay: pair.requiredDelay, execution: execution, now: now,
                    transportIntervalWhenDropping: inputDropped ? frame.duration.seconds : nil,
                    inputArrival: settings.presentationMode == .responsive ? frame.arrivalTime : nil,
                    contentHitch: contentHitch,
                    reducedLatencyScale: activePairUsedPanFastScale || activePairUsedFastPanVTSkip)
                if !activePairUsedFastPanVTSkip && pair.evaluate && !pair.probe
                    && hybrid?.supportsAdaptiveFlowScale == true
                {
                    thermalOverload.record(
                        execution: execution, interval: pair.interval,
                        usedFastScale: activePairUsedFastFlowScale,
                        thermalState: thermalStateProvider(), now: now,
                        enabled: thermalSoftDownshiftEnabled)
                }
                mailbox.mutate(generation) {
                    $0.fgHeld = presentation.held
                    $0.fgProbePairs = presentation.probes
                    $0.fgBypassedPairs = presentation.bypassedPairs
                    $0.fgHoldTransitions = presentation.transitions
                    $0.phaseSamples = presentation.sampleCount
                }
            }
            activePair = nil
        }
        if plan?.input != frame.size { try configure(size: frame.size, transportDuration: frame.duration) }
        guard let plan else { throw PipelineError(AppText("处理计划未建立", "The processing plan has not been set.")) }
        let geometryChanged = previous.map { $0.original.contentRect != frame.contentRect } ?? false
        let didReset = resetHistory != .none || geometryChanged
        if didReset {
            if resetHistory == .none {
                mailbox.recordHistoryReset(frame, reason: .contentRectChanged, generation: generation)
            }
            let retainsReadiness =
                (resetHistory == .reference || resetHistory == .continuousCadence) && !geometryChanged
            let preservesClock =
                preserveContinuousClockEnabled && resetHistory == .continuousCadence && !geometryChanged
                && (previous.map {
                    let gap = CMTimeSubtract(frame.presentationTime, $0.original.presentationTime)
                    return gap.isNumeric && gap.seconds > 0 && gap.seconds <= ContentCadence.maximumInterpolationGap
                } ?? false)
            presentation.resetTiming(
                retainingReadinessAt: retainsReadiness ? started : nil,
                preservingClock: preservesClock)
            mailbox.mutate(generation) { $0.phaseSamples = presentation.sampleCount }
            previous = nil
            submittedPair = false
            flowInterpolator?.reset()
            hybrid?.reset()
            fastPanGuard.reset()
            adaptiveFlowScale.reset()
            fastPanPreSwitch.reset()
            if fastPanGuardWasActive {
                fastPanGuardWasActive = false
                mailbox.mutate(generation) { $0.fastPanGuardActive = false }
            }
        }
        if !didReset,
            expiredPhaseSlipOffset.isNumeric, CMTimeCompare(expiredPhaseSlipOffset, .zero) != 0
        {
            presentation.rebaseCaptureClock(
                ptsShift: expiredPhaseSlipOffset.seconds, pts: frame.presentationTime.seconds,
                arrival: frame.arrivalTime)
        }
        let period = schedulingInterval?.seconds
        let anchor = presentation.anchor(
            pts: frame.presentationTime.seconds, arrival: frame.arrivalTime,
            interval: period ?? contentDuration?.seconds ?? frame.duration.seconds)
        mailbox.mutate(generation) { $0.captureJitterMilliseconds = presentation.clock.jitter * 1000 }
        if didReset, plan.multiplier > 1, let contentDuration, contentDuration.isNumeric, contentDuration.seconds > 0 {
            let sixtyHzGuard =
                interactiveSixtyGuardEnabled && dynamicCadenceCapEnabled && plan.multiplier == 2
                && settings.source != .window && ContentCadence.isSixtyHzTransport(frame.duration.seconds)
            if sixtyHzGuard || presentation.hasLearnedDelay {
                let resetDuration =
                    sixtyHzGuard
                    ? frame.duration
                    : CMTimeMultiplyByRatio(contentDuration, multiplier: 1, divisor: Int32(plan.multiplier))
                emitPassthrough(
                    frame, duration: resetDuration, anchor: anchor, plan: plan,
                    countAsPassthrough: false, activatePassthrough: false, emit: emit)
            } else {
                let duration = CMTimeMultiplyByRatio(contentDuration, multiplier: 1, divisor: Int32(plan.multiplier))
                // Show the cut/pause endpoint immediately, without interpolating across the discontinuity.
                emit(
                    packet(
                        frame.timed(at: frame.presentationTime, duration: duration), original: frame, generated: false,
                        plan: plan))
            }
        }
        if flowInterpolator != nil || hybrid != nil {
            defer { previous = (frame, frame) }
            guard let previous else {
                // Warm the first downscaled reference during the gap before frame B arrives.
                if let hybrid { _ = try? hybrid.lowFrame(frame) }
                return
            }
            let delta = CMTimeSubtract(frame.presentationTime, previous.original.presentationTime)
            guard delta.isNumeric, delta.seconds > 0, delta.seconds <= ContentCadence.maximumInterpolationGap else {
                return
            }
            if shouldPassthroughHarmonicSixty(
                delta: delta, schedulingInterval: schedulingInterval, transportDuration: frame.duration, plan: plan)
            {
                let passthroughDuration =
                    delta.seconds < frame.duration.seconds * 1.45 ? delta : (schedulingInterval ?? frame.duration)
                emitPassthrough(frame, duration: passthroughDuration, anchor: anchor, plan: plan, emit: emit)
                return
            }
            let hitchPeriod = contentHitch ? schedulingInterval : nil
            if plan.multiplier == 4 && delta.seconds < 1.0 / 31.0 && hitchPeriod == nil {
                let passthroughDuration =
                    delta.seconds < frame.duration.seconds * 1.45 ? delta : (schedulingInterval ?? frame.duration)
                emitPassthrough(frame, duration: passthroughDuration, anchor: anchor, plan: plan, emit: emit)
                return
            }
            let duration = CMTimeMultiplyByRatio(hitchPeriod ?? delta, multiplier: 1, divisor: Int32(plan.multiplier))
            let placements = ContentCadence.interpolationPlacements(
                previous: previous.original.presentationTime, current: frame.presentationTime,
                multiplier: plan.multiplier, hitchPeriod: hitchPeriod)
            beginPair(frame, anchor: anchor, interval: period ?? delta.seconds, plan: plan)
            let endpoint = frame.timed(at: frame.presentationTime, duration: duration)
            let probe = activePair?.probe == true
            let bypass = activePair?.evaluate == false
            if probe || bypass { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
            if bypass {
                completed = true
                return
            }
            guard !placements.isEmpty else {
                // A make-up pair shorter than one output interval has no room for a generated image.
                if !probe { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
                return
            }
            if let hybrid {
                do {
                    if try await hybridInterpolate(
                        hybrid, previous: previous.original, current: frame, placements: placements,
                        outputDuration: duration, multiplier: plan.multiplier, plan: plan, emit: emit)
                    {
                        consecutiveTransientVTErrors = 0
                        if !probe { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
                        completed = true
                        return
                    }
                    try configureOpticalFlow(size: frame.size)
                    self.hybrid = nil
                } catch {
                    if canFallbackHybridLowTo720(error: error, hybrid: hybrid, plan: plan) {
                        let failedLow = hybrid.low
                        let targetLow = HybridInterpolator.lowSize(
                            for: plan.input, maxHeight: Self.hybridLowFallbackHeight,
                            allowIdentity: hybrid1080pAllowed && plan.multiplier == 2)
                        hybridLowHeightFallback = Self.hybridLowFallbackHeight
                        hybridLowFallbackFromSize = failedLow
                        hybridLowFallbackCount += 1
                        consecutiveTransientVTErrors = 0
                        let chain = Self.formatErrorChain(error)
                        let fallbackCount = hybridLowFallbackCount
                        print(
                            "PLAYGLIDE_VT_LOW_FALLBACK generation=\(generation) input=\(plan.input)"
                                + " requestedBackend=\(settings.backend.rawValue) activeBackend=hybrid"
                                + " requestedQuality=\(settings.hybridQuality.rawValue)"
                                + " failedLow=\(failedLow) fallbackLow=\(targetLow?.description ?? "720p")"
                                + " count=\(fallbackCount) errorChain=\"\(chain)\"")
                        hybrid.endSessions()
                        self.plan = nil
                        self.hybrid = nil
                        self.processor = nil
                        submittedPair = false
                        mailbox.mutate(generation) { $0.hybridLowFallbackCount = fallbackCount }
                        if !probe {
                            emitPassthrough(
                                frame, duration: frame.duration, anchor: anchor, plan: plan,
                                countAsPassthrough: false, activatePassthrough: false, emit: emit)
                        }
                        return
                    }
                    if hybridLowHeightFallback != nil, !hasDeliveredHybridMidpoint,
                        Self.isHybridLowFallbackError(error)
                    {
                        let chain = Self.formatErrorChain(error)
                        let failedFrom = hybridLowFallbackFromSize?.description ?? "1080p"
                        print(
                            "PLAYGLIDE_VT_LOW_FALLBACK_FAILED generation=\(generation) input=\(plan.input)"
                                + " failedFrom=\(failedFrom) fallbackLow=\(hybrid.low) errorChain=\"\(chain)\"")
                        hybrid.endSessions()
                        self.plan = nil
                        self.hybrid = nil
                        self.processor = nil
                        submittedPair = false
                        throw PipelineError(
                            AppText(
                                "\(failedFrom) 与自动降级 \(hybrid.low) 的 VideoToolbox 低延迟插帧均失败（\(chain)）；请切换其他插帧后端或关闭补帧",
                                "VideoToolbox low-latency interpolation failed at both \(failedFrom)"
                                    + " and the automatic \(hybrid.low) fallback (\(chain))."
                                    + " Switch to another interpolation backend or turn interpolation off."))
                    }
                    guard !(error is CancellationError), consecutiveTransientVTErrors < 2 else { throw error }
                    consecutiveTransientVTErrors += 1
                    hybrid.endSessions()
                    self.plan = nil
                    self.hybrid = nil
                    self.processor = nil
                    submittedPair = false
                    if !probe {
                        emitPassthrough(
                            frame, duration: frame.duration, anchor: anchor, plan: plan,
                            countAsPassthrough: false, activatePassthrough: false, emit: emit)
                    }
                    return
                }
            }
            if let flowInterpolator, let placement = placements.first {
                let pixel = try flowInterpolator.interpolate(
                    previous: previous.original, current: frame, phase: placement.phase)
                let generated = VideoFrame(
                    pixelBuffer: pixel,
                    presentationTime: placement.time,
                    duration: duration, sequence: frame.sequence, arrivalTime: frame.arrivalTime,
                    windowStamp: frame.windowStamp)
                var midpoint = packet(generated, original: previous.original, generated: true, plan: plan)
                midpoint.opticalFlowTiming = flowInterpolator.timing
                emit(midpoint)
                if !probe { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
                completed = true
            }
            return
        }
        if plan.multiplier == 1 {
            mailbox.mutate(generation) { $0.activeEffectiveMultiplier = 1 }
            let contentHint =
                (contentDuration?.isNumeric == true && (contentDuration?.seconds ?? 0) > 0)
                ? contentDuration?.seconds : nil
            emit(
                packet(
                    frame, original: frame, generated: false, plan: plan,
                    displayIntervalOverride: contentHint))
            return
        }
        guard let sourcePool, let destinationPool, let processor else {
            throw PipelineError(AppText("处理器未初始化", "The frame processor has not been initialized."))
        }
        if let existing = previous {
            let delta = CMTimeSubtract(frame.presentationTime, existing.original.presentationTime)
            if delta.isNumeric, delta.seconds > 0, delta.seconds <= ContentCadence.maximumInterpolationGap,
                shouldPassthroughHarmonicSixty(
                    delta: delta, schedulingInterval: schedulingInterval, transportDuration: frame.duration, plan: plan)
            {
                let passthroughDuration =
                    delta.seconds < frame.duration.seconds * 1.45 ? delta : (schedulingInterval ?? frame.duration)
                previous = (nil, frame)
                submittedPair = false
                emitPassthrough(frame, duration: passthroughDuration, anchor: anchor, plan: plan, emit: emit)
                return
            }
        }
        let converted = try prepareVTSource(frame, pool: sourcePool)
        defer { previous = (converted, frame) }
        guard let previous else { return }  // Warm up: start pacing with the first genuine generated frame.
        let previousConverted =
            try previous.converted ?? prepareVTSource(previous.original, pool: sourcePool)
        let delta = CMTimeSubtract(frame.presentationTime, previousConverted.presentationTime)
        guard delta.isNumeric, delta.seconds > 0, delta.seconds <= ContentCadence.maximumInterpolationGap else {
            return
        }
        // Do not generate above 120 fps while content cadence is being established.
        // A 30/60 stream may start on its second copy; retain the next true endpoint.
        let hitchPeriod = contentHitch ? schedulingInterval : nil
        if plan.multiplier == 4 && delta.seconds < 1.0 / 31.0 && hitchPeriod == nil {
            let passthroughDuration =
                delta.seconds < frame.duration.seconds * 1.45 ? delta : (schedulingInterval ?? frame.duration)
            submittedPair = false
            emitPassthrough(frame, duration: passthroughDuration, anchor: anchor, plan: plan, emit: emit)
            return
        }
        let outputDuration = CMTimeMultiplyByRatio(hitchPeriod ?? delta, multiplier: 1, divisor: Int32(plan.multiplier))
        beginPair(frame, anchor: anchor, interval: period ?? delta.seconds, plan: plan)
        let endpoint = frame.timed(at: frame.presentationTime, duration: outputDuration)
        let probe = activePair?.probe == true
        let bypass = activePair?.evaluate == false
        if probe || bypass { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
        if bypass {
            // FRC's internal sequential references no longer match after a bypass.
            submittedPair = false
            completed = true
            return
        }
        let placements = ContentCadence.interpolationPlacements(
            previous: previousConverted.presentationTime, current: frame.presentationTime,
            multiplier: plan.multiplier, hitchPeriod: hitchPeriod)
        guard !placements.isEmpty else {
            // FRC's sequential references no longer match after a pair without generated images.
            submittedPair = false
            if !probe { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
            return
        }
        // FRC accepts any phase. VT low latency stays on its native phases; see `lowLatencyPhases`.
        let phases =
            plan.backend == .lowLatency
            ? ContentCadence.lowLatencyPhases(count: placements.count, multiplier: plan.multiplier)
            : placements.map(\.phase)
        let pairIsHDR10 =
            preservesFlowHDR10
            && previous.original.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
            && frame.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
        let destinations = try placements.map { try destinationPool.makeVTFrame(at: $0.time, hdr10PQ: pairIsHDR10) }
        let currentVT = try vtFrame(converted)
        let previousVT = try vtFrame(previousConverted)
        if plan.backend == .frameRateConversion {
            guard let readOnlyOutputPool else {
                throw PipelineError(AppText("FRC 只读输出池未建立", "The FRC read-only output pool has not been created."))
            }
            // The frame-output overload rejects ordinary FRC on this SDK (-19740).
            // Use the documented completion API per phase, retaining its reference cache.
            for (index, destination) in destinations.enumerated() {
                let mode: VTFrameRateConversionParameters.SubmissionMode =
                    index == 0
                    ? (submittedPair ? .sequential : .random) : .sequentialReferencesUnchanged
                guard
                    let parameters = VTFrameRateConversionParameters(
                        sourceFrame: previousVT, nextFrame: currentVT, opticalFlow: nil,
                        interpolationPhase: [phases[index]], submissionMode: mode, destinationFrames: [destination])
                else {
                    throw PipelineError(AppText("FRC 逐帧参数创建失败", "Could not create FRC frame parameters."))
                }
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                    processor.process(
                        parameters: parameters,
                        completionHandler: { _, error in
                            if let error { continuation.resume(throwing: error) } else { continuation.resume() }
                        })
                }
                // Consume into a separately owned read-only buffer after native completion;
                // caller-owned FRC destination buffers must never be published while writable.
                let pixel: CVReadOnlyPixelBuffer
                if pairIsHDR10 || zeroCopyVTInputEnabled {
                    pixel = try converter.copyReadOnly(
                        from: destination.buffer, pool: readOnlyOutputPool, hdr10PQ: pairIsHDR10)
                } else {
                    pixel = try converter.render(CIImage(cvPixelBuffer: destination.buffer), pool: readOnlyOutputPool)
                }
                let video = VideoFrame(
                    pixelBuffer: pixel, presentationTime: destination.presentationTimeStamp,
                    duration: outputDuration, sequence: frame.sequence, arrivalTime: frame.arrivalTime,
                    windowStamp: frame.windowStamp)
                emit(packet(video, original: previous.original, generated: true, plan: plan))
            }
        } else {
            guard
                let parameters = VTLowLatencyFrameInterpolationParameters(
                    sourceFrame: currentVT, previousFrame: previousVT, interpolationPhase: phases,
                    destinationFrames: destinations)
            else {
                throw PipelineError(
                    AppText("低延迟逐帧参数创建失败", "Could not create low-latency interpolation frame parameters."))
            }
            var ready: [Int: VTFrameProcessorFrame.ReadOnlyFrame] = [:]
            var nextIndex = 0
            do {
                for try await output in processor.process(parameters: parameters) {
                    guard
                        let index = destinations.firstIndex(where: {
                            CMTimeCompare($0.presentationTimeStamp, output.timeStamp) == 0
                        }),
                        ready[index] == nil, index >= nextIndex
                    else {
                        throw PipelineError(
                            AppText(
                                "处理器返回重复或未知的输出时间戳", "The processor returned a duplicate or unknown output timestamp."))
                    }
                    ready[index] = output
                    while let next = ready.removeValue(forKey: nextIndex) {
                        let video = VideoFrame(
                            pixelBuffer: next.frame, presentationTime: next.timeStamp,
                            duration: outputDuration, sequence: frame.sequence, arrivalTime: frame.arrivalTime,
                            windowStamp: frame.windowStamp)
                        emit(packet(video, original: previous.original, generated: true, plan: plan))
                        nextIndex += 1
                    }
                }
                guard nextIndex == destinations.count else {
                    throw PipelineError(
                        AppText(
                            "处理器未返回预期数量的生成帧", "The processor returned an unexpected number of interpolated frames."))
                }
                consecutiveTransientVTErrors = 0
            } catch {
                guard !(error is CancellationError), consecutiveTransientVTErrors < 2 else { throw error }
                consecutiveTransientVTErrors += 1
                self.plan = nil
                self.processor?.endSession()
                self.processor = nil
                submittedPair = false
                emitPassthrough(
                    frame, duration: frame.duration, anchor: anchor, plan: plan,
                    countAsPassthrough: false, activatePassthrough: false, emit: emit)
                return
            }
        }
        submittedPair = true
        if !probe { emit(packet(endpoint, original: frame, generated: false, plan: plan)) }
        completed = true
    }

    private static func streamVTOutputs(
        _ session: VTFrameProcessor, parameters: VTLowLatencyFrameInterpolationParameters
    ) -> some AsyncSequence<VTFrameProcessorFrame.ReadOnlyFrame, any Error> {
        session.process(parameters: parameters)
    }

    /// Computes the remaining scheduling budget (in seconds) that `hybridInterpolate` can afford to wait
    /// for concurrent media-engine motion estimation after the VT midpoint is already ready.
    static func motionWaitBudget(
        pair: LivePairTiming?, midpointPTS: Double, now: Double, deferredCompose: Bool,
        audioDelayFloor: Double = 0
    ) -> Double {
        guard let pair, pair.evaluate, midpointPTS.isFinite, now.isFinite else { return 0 }
        let composeReserve = deferredCompose ? 0.0025 : 0.0045
        let effectiveDelay = max(pair.delay, audioDelayFloor.isFinite && audioDelayFloor > 0 ? audioDelayFloor : 0)
        let midpointDeadline = pair.anchor + effectiveDelay + midpointPTS - pair.sourcePTS
        let remaining = midpointDeadline - now - composeReserve
        let maximumWait = min(0.006, pair.outputInterval * 0.45)
        return max(0, min(maximumWait, remaining))
    }

    /// Streams native low-latency VT phases (0.5 for 2×; 0.25/0.5/0.75 for 4×), sharing one media-engine
    /// motion-estimation pass across all generated phases of the pair and emitting each phase as soon as ready.
    /// Returns false when a window pair can still be rendered entirely by optical flow.
    private func hybridInterpolate(
        _ hybrid: HybridInterpolator, previous: VideoFrame, current: VideoFrame,
        placements: [(phase: Float, time: CMTime)], outputDuration: CMTime, multiplier: Int,
        plan: ProcessingPlan, emit: @escaping @Sendable (PresentationFrame) -> Void
    ) async throws -> Bool {
        let started = mediaHostTime()
        _ = hybrid.drainLowFramePreparation()
        let phases = ContentCadence.lowLatencyPhases(count: placements.count, multiplier: multiplier)
        let currentThermal = thermalStateProvider()
        let thermalFastScale = thermalOverload.shouldUseFastScale(
            thermalState: currentThermal, now: started,
            enabled: thermalSoftDownshiftEnabled && hybrid.supportsAdaptiveFlowScale)
        var prePreparedLow: (previous: CVReadOnlyPixelBuffer, current: CVReadOnlyPixelBuffer)?
        var preEvaluatedMotion: HybridInterpolator.MotionFields?
        var preEvaluatedMotionTimedOut = false
        var preEvaluatedPanMetrics = false
        let canSkipVTForActiveFastPan =
            fastPanSkipVT && isFastPanGuardEnabled && fastPanGuard.isActive
            && activePair?.bootstrap != true && presentation.hasFullScaleFloor
            && hybridVTStreamObserver == nil
        if canSkipVTForActiveFastPan {
            let skipPrevLow = try hybrid.lowFrame(previous)
            let skipCurrLow = try hybrid.lowFrame(current)
            let motionHandle = hybrid.startMotionEstimation(previous: previous, current: current)
            let waitResult = await motionHandle?.wait(budget: 0.008)
            let skipResolvedMotion = waitResult?.fields
            let skipTimedOut = waitResult?.timedOut ?? false
            let panMetrics: FastPanGuard.Metrics
            if let backward = skipResolvedMotion?.backward {
                panMetrics = FastPanGuard.measure(backwardMotion: backward, referenceSize: hybrid.motionSize)
            } else {
                panMetrics = FastPanGuard.Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
            }
            let fastPanBypass = fastPanGuard.evaluate(metrics: panMetrics, enabled: isFastPanGuardEnabled)
            adaptiveFlowScale.evaluate(
                metrics: panMetrics, enabled: hybrid.supportsAdaptiveFlowScale, preSwitched: false)
            hybrid.recordSceneMotion(panP80: panMetrics.p80)
            if fastPanBypass != fastPanGuardWasActive {
                fastPanGuardWasActive = fastPanBypass
                mailbox.mutate(generation) { $0.fastPanGuardActive = fastPanBypass }
            }
            if fastPanBypass {
                activePairUsedFastPanVTSkip = true
                let lowPreparationTiming = hybrid.drainLowFramePreparation(preSwitchCPU: 0)
                let readyAt = mediaHostTime()
                let motionOutcome: String
                if skipResolvedMotion?.forward != nil {
                    motionOutcome = "both"
                } else if skipTimedOut {
                    motionOutcome = skipResolvedMotion?.backward != nil ? "timeout_bwd" : "timeout_none"
                } else if skipResolvedMotion?.backward != nil {
                    motionOutcome = "backward"
                } else {
                    motionOutcome = "none"
                }
                for (idx, placement) in placements.enumerated() {
                    let hybridTiming = HybridReadinessTiming.compute(
                        submittedAt: readyAt,
                        vtReadyAt: readyAt,
                        motionStartedAt: skipResolvedMotion?.timing?.startedAt,
                        backwardFinishedAt: skipResolvedMotion?.timing?.backwardFinishedAt,
                        forwardFinishedAt: skipResolvedMotion?.timing?.forwardFinishedAt,
                        afterMotionWaitAt: readyAt,
                        timedOut: skipTimedOut,
                        downscaleDetail: idx == 0 ? lowPreparationTiming : nil,
                        usedFastScale: false,
                        preVTHUDInpaint: false,
                        motionOutcome: motionOutcome)
                    let pixel = phases[idx] <= 0.5 ? previous.pixelBuffer : current.pixelBuffer
                    mailbox.mutate(generation) { $0.fastPanGuardFrames += 1 }
                    let generated = VideoFrame(
                        pixelBuffer: pixel, presentationTime: placement.time,
                        duration: outputDuration, sequence: current.sequence, arrivalTime: current.arrivalTime,
                        windowStamp: current.windowStamp)
                    var packetFrame = packet(generated, original: previous, generated: true, plan: plan)
                    packetFrame.hybridRecipe = nil
                    packetFrame.opticalFlowTiming = OpticalFlowTiming(
                        conversion: nil, downscale: idx == 0 ? readyAt - started : 0,
                        forward: 0, backward: hybridTiming.motionWait,
                        reconstruction: 0, hybrid: hybridTiming)
                    emit(packetFrame)
                    hasDeliveredHybridMidpoint = true
                }
                return true
            }
            // Exit pair: FastPanGuard just turned OFF; reuse low1080 + already-finished ME and fall through to VT.
            prePreparedLow = (skipPrevLow, skipCurrLow)
            preEvaluatedMotion = skipResolvedMotion
            preEvaluatedMotionTimedOut = skipTimedOut
            preEvaluatedPanMetrics = true
        }
        var useFastFlowScale =
            hybrid.supportsAdaptiveFlowScale && !fastPanGuard.isActive
            && (adaptiveFlowScale.isFastScale || thermalFastScale)
        var preSwitchedFastFlowScale = false
        var preSwitchCPU: Double = 0
        var preEstimate: FastPanPreSwitchEstimator.Estimate = .calm
        let previousLow1080: CVReadOnlyPixelBuffer
        let currentLow1080: CVReadOnlyPixelBuffer
        var activePreviousLow: CVReadOnlyPixelBuffer
        var activeCurrentLow: CVReadOnlyPixelBuffer
        var vtPreviousLow: CVReadOnlyPixelBuffer
        var vtCurrentLow: CVReadOnlyPixelBuffer
        var activeLowSize = hybrid.low
        var activeVTSession = hybrid.session
        var destinations: [VTFrameProcessorFrame] = []
        let currentIsBGRA = current.pixelBuffer.withUnsafeBuffer {
            CVPixelBufferGetPixelFormatType($0) == kCVPixelFormatType_32BGRA
        }
        let destinationIsHDR10 =
            hybrid.input == hybrid.low && current.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
        var preVTHUDInpaintApplied = false
        var fastScalePrepared = false
        var fullScalePrepared = false

        // When PLAYGLIDE_PREVT_FULL_BATCH is enabled on 4K NV12 inputs, run FastPanPreSwitch directly on the
        // CPU-resident 4K frame BEFORE encoding GPU work so both onset fast-pan pre-switch (Path B) and
        // full-scale panning (`shrink 4K->1056p + inpaint`) collapse into ONE MTLCommandBuffer + wait.
        let direct4KPreSwitch =
            prePreparedLow == nil && hybrid.isPreVTFullBatchEnabled && hybrid.isPreVTBatchCommandEnabled
            && !currentIsBGRA && hybrid.input != hybrid.low
        if direct4KPreSwitch && !useFastFlowScale && hybrid.supportsAdaptiveFlowScale && !fastPanGuard.isActive
            && adaptiveFlowScalePreSwitchEnabled && adaptiveFlowScale.allowsPreSwitch
        {
            let preSwitchStarted = mediaHostTime()
            preEstimate = fastPanPreSwitch.estimate(
                previousFrame: previous, previousLow: previous.pixelBuffer,
                currentFrame: current, currentLow: current.pixelBuffer)
            preSwitchCPU = max(0, mediaHostTime() - preSwitchStarted)
            if preEstimate.shouldPreSwitch {
                useFastFlowScale = true
                preSwitchedFastFlowScale = true
            }
        }

        // Path A (sustained fast-pan, or onset pre-switch from direct 4K estimation): batch low1080 + fast720
        // + HUD inpaint into one serial MTLCommandBuffer when batched Pre-VT command mode is enabled.
        if prePreparedLow == nil, useFastFlowScale, !currentIsBGRA, let fastSession = hybrid.adaptiveFastSession,
            hybrid.isPreVTBatchCommandEnabled,
            let batched = hybrid.prepareFastLowPairBatched(
                previous: previous, current: current,
                allowPreVTHUDInpaint: adaptiveFlowScale.isFastScale || preSwitchedFastFlowScale
                    || (hybrid.shouldInpaintBaseLowForPan && currentThermal != .critical)),
            let fastDests = try? placements.map({ try hybrid.fastDestination(at: $0.time, hdr10PQ: false) })
        {
            previousLow1080 = batched.previousLow1080
            currentLow1080 = batched.currentLow1080
            activePreviousLow = batched.fastPrevious
            activeCurrentLow = batched.fastCurrent
            vtPreviousLow = batched.vtPrevious
            vtCurrentLow = batched.vtCurrent
            preVTHUDInpaintApplied = batched.preVTHUDInpaintApplied
            activeLowSize = hybrid.fastFlowScaleSize
            activeVTSession = fastSession
            destinations = fastDests
            fastScalePrepared = true
        } else if prePreparedLow == nil, direct4KPreSwitch && !useFastFlowScale,
            {
                let preEstimatePanOnset =
                    preEstimate.tiles.filter {
                        $0.psr >= FastPanPreSwitchEstimator.minimumPSR && $0.magNorm >= 0.004
                    }.count >= 2
                return hybrid.supportsAdaptiveFlowScale && !fastPanGuard.isActive
                    && (hybrid.shouldInpaintBaseLowForPan || preEstimatePanOnset)
            }(),
            let batchedFull = hybrid.prepareFullLowPairBatched(previous: previous, current: current)
        {
            previousLow1080 = batchedFull.previousLow1080
            currentLow1080 = batchedFull.currentLow1080
            activePreviousLow = batchedFull.previousLow1080
            activeCurrentLow = batchedFull.currentLow1080
            vtPreviousLow = batchedFull.vtPrevious
            vtCurrentLow = batchedFull.vtCurrent
            preVTHUDInpaintApplied = batchedFull.preVTHUDInpaintApplied
            fullScalePrepared = true
        } else {
            if let prePreparedLow {
                previousLow1080 = prePreparedLow.previous
                currentLow1080 = prePreparedLow.current
            } else {
                previousLow1080 = try hybrid.lowFrame(previous)
                currentLow1080 = try hybrid.lowFrame(current)
            }
            if prePreparedLow == nil && !direct4KPreSwitch && !useFastFlowScale
                && hybrid.supportsAdaptiveFlowScale && !fastPanGuard.isActive
                && adaptiveFlowScalePreSwitchEnabled && adaptiveFlowScale.allowsPreSwitch
            {
                let preSwitchStarted = mediaHostTime()
                preEstimate = fastPanPreSwitch.estimate(
                    previousFrame: previous, previousLow: previousLow1080,
                    currentFrame: current, currentLow: currentLow1080)
                preSwitchCPU = max(0, mediaHostTime() - preSwitchStarted)
                if preEstimate.shouldPreSwitch {
                    useFastFlowScale = true
                    preSwitchedFastFlowScale = true
                }
            }
            activePreviousLow = previousLow1080
            activeCurrentLow = currentLow1080
            vtPreviousLow = previousLow1080
            vtCurrentLow = currentLow1080
        }
        let selectPairIDs = (ObjectIdentifier(previousLow1080), ObjectIdentifier(currentLow1080))
        if useFastFlowScale, !fastScalePrepared, let fastSession = hybrid.adaptiveFastSession {
            // Path B (pre-switched fast-pan after CPU fastPanPreSwitch readback): batch fast720 + HUD inpaint
            // into one serial MTLCommandBuffer when batched Pre-VT command mode is enabled.
            if !currentIsBGRA, hybrid.isPreVTBatchCommandEnabled,
                let batched = hybrid.prepareFastLowPairBatched(
                    previous: previous, current: current,
                    existingPreviousLow: previousLow1080, existingCurrentLow: currentLow1080),
                let fastDests = try? placements.map({ try hybrid.fastDestination(at: $0.time, hdr10PQ: false) })
            {
                activePreviousLow = batched.fastPrevious
                activeCurrentLow = batched.fastCurrent
                vtPreviousLow = batched.vtPrevious
                vtCurrentLow = batched.vtCurrent
                preVTHUDInpaintApplied = batched.preVTHUDInpaintApplied
                activeLowSize = hybrid.fastFlowScaleSize
                activeVTSession = fastSession
                destinations = fastDests
            } else if let fastPrev = try? hybrid.fastLowFrame(previous, from: previousLow1080),
                let fastCurr = try? hybrid.fastLowFrame(current, from: currentLow1080),
                let fastDests = try? placements.map({ try hybrid.fastDestination(at: $0.time, hdr10PQ: false) })
            {
                activePreviousLow = fastPrev
                activeCurrentLow = fastCurr
                if !currentIsBGRA,
                    let cleanPair = hybrid.inpaintLowPair(
                        previousLow: fastPrev, currentLow: fastCurr,
                        size: hybrid.fastFlowScaleSize, selectPairIDs: selectPairIDs,
                        persistReferencePrevious: previousLow1080, persistReferenceCurrent: currentLow1080)
                {
                    vtPreviousLow = cleanPair.previous
                    vtCurrentLow = cleanPair.current
                    preVTHUDInpaintApplied = true
                } else {
                    vtPreviousLow = fastPrev
                    vtCurrentLow = fastCurr
                }
                activeLowSize = hybrid.fastFlowScaleSize
                activeVTSession = fastSession
                destinations = fastDests
            } else {
                useFastFlowScale = false
                preSwitchedFastFlowScale = false
            }
        }
        if !useFastFlowScale {
            if !fullScalePrepared {
                let preEstimatePanOnset =
                    preEstimate.tiles.filter {
                        $0.psr >= FastPanPreSwitchEstimator.minimumPSR && $0.magNorm >= 0.004
                    }.count >= 2
                if !currentIsBGRA && hybrid.supportsAdaptiveFlowScale && !fastPanGuard.isActive
                    && (hybrid.shouldInpaintBaseLowForPan || preEstimatePanOnset),
                    let cleanPair = hybrid.inpaintLowPair(
                        previousLow: previousLow1080, currentLow: currentLow1080,
                        size: hybrid.low, selectPairIDs: selectPairIDs)
                {
                    vtPreviousLow = cleanPair.previous
                    vtCurrentLow = cleanPair.current
                    preVTHUDInpaintApplied = true
                }
            }
            destinations = try placements.map {
                try hybrid.destination(
                    at: $0.time, hdr10PQ: destinationIsHDR10, copyChromaLocationFrom: current.pixelBuffer)
            }
        }
        activePairUsedFastFlowScale = useFastFlowScale
        activePairUsedPanFastScale =
            useFastFlowScale && (adaptiveFlowScale.isFastScale || preSwitchedFastFlowScale)
        var previousVT: VTFrameProcessorFrame?
        var currentVT: VTFrameProcessorFrame?
        vtPreviousLow.withUnsafeBuffer {
            previousVT = VTFrameProcessorFrame(buffer: $0, presentationTimeStamp: previous.presentationTime)
        }
        vtCurrentLow.withUnsafeBuffer {
            currentVT = VTFrameProcessorFrame(buffer: $0, presentationTimeStamp: current.presentationTime)
        }
        guard let previousVT, let currentVT,
            let parameters = VTLowLatencyFrameInterpolationParameters(
                sourceFrame: currentVT, previousFrame: previousVT, interpolationPhase: phases,
                destinationFrames: destinations)
        else { throw PipelineError(AppText("混合插帧参数创建失败", "Could not create hybrid interpolation frame parameters.")) }
        let downscaled = mediaHostTime()
        let streamInjection = hybridVTStreamObserver?(activeLowSize) ?? .passthrough
        if case .failImmediately(let injectedError) = streamInjection {
            let motionHandle = hybrid.startMotionEstimation(previous: previous, current: current)
            _ = hybrid.drainLowFramePreparation(preSwitchCPU: preSwitchCPU)
            let canFallback =
                settings.source == .window && multiplier == 2 && !(injectedError is CancellationError)
            hybrid.cancelPendingMotionEstimation()
            _ = await motionHandle?.value
            if canFallback { return false }
            throw injectedError
        }
        let failAfterCount: Int?
        let failAfterError: (any Error)?
        if case .failAfterDelivering(let count, let injectedError) = streamInjection {
            failAfterCount = count
            failAfterError = injectedError
        } else {
            failAfterCount = nil
            failAfterError = nil
        }
        // Submit ANE VT before kicking off auxiliary 540p downscale + media-engine motion estimation.
        let vtOutputs = Self.streamVTOutputs(activeVTSession, parameters: parameters)
        let motionHandle =
            preEvaluatedPanMetrics ? nil : hybrid.startMotionEstimation(previous: previous, current: current)
        let lowPreparationTiming = hybrid.drainLowFramePreparation(preSwitchCPU: preSwitchCPU)
        var ready: [Int: (frame: VTFrameProcessorFrame.ReadOnlyFrame, vtReadyAt: Double)] = [:]
        var nextIndex = 0
        var resolvedMotion: HybridInterpolator.MotionFields? = preEvaluatedMotion
        var awaitedMotion = preEvaluatedPanMetrics
        var evaluatedPanMetrics = preEvaluatedPanMetrics
        do {
            for try await output in vtOutputs {
                let vtReadyAt = mediaHostTime()
                guard
                    let index = destinations.firstIndex(where: {
                        CMTimeCompare($0.presentationTimeStamp, output.timeStamp) == 0
                    }),
                    ready[index] == nil, index >= nextIndex
                else {
                    throw PipelineError(
                        AppText(
                            "混合插帧返回重复或未知的输出时间戳",
                            "Hybrid interpolation returned a duplicate or unknown output timestamp."))
                }
                ready[index] = (output, vtReadyAt)
                while let entry = ready.removeValue(forKey: nextIndex) {
                    let next = entry.frame
                    var motionTimedOut = preEvaluatedMotionTimedOut
                    if !awaitedMotion {
                        if boundedMotionWaitEnabled {
                            let audioFloor =
                                settings.source == .captureCard && settings.audioEnabled
                                ? settings.presentationMode.audioVideoDelayFloor(
                                    multiplier: plan.multiplier, contentInterval: activePair?.interval) : 0
                            let budget = Self.motionWaitBudget(
                                pair: activePair, midpointPTS: next.timeStamp.seconds,
                                now: entry.vtReadyAt, deferredCompose: true,
                                audioDelayFloor: audioFloor)
                            let result = await motionHandle?.wait(budget: budget)
                            resolvedMotion = result?.fields
                            motionTimedOut = result?.timedOut ?? false
                        } else {
                            resolvedMotion = await motionHandle?.value
                        }
                        awaitedMotion = true
                    } else if let latest = motionHandle?.currentBest {
                        // Multi-phase (3×/4×) pairs pick up completed bidirectional ME on later phases
                        // without blocking if phase 0 timed out early.
                        resolvedMotion = latest
                    }
                    let interpolated = mediaHostTime()
                    let motionOutcome: String
                    if resolvedMotion?.forward != nil {
                        motionOutcome = "both"
                    } else if motionTimedOut {
                        motionOutcome = resolvedMotion?.backward != nil ? "timeout_bwd" : "timeout_none"
                    } else if resolvedMotion?.backward != nil {
                        motionOutcome = "backward"
                    } else {
                        motionOutcome = "none"
                    }
                    let hybridTiming = HybridReadinessTiming.compute(
                        submittedAt: downscaled,
                        vtReadyAt: entry.vtReadyAt,
                        motionStartedAt: resolvedMotion?.timing?.startedAt,
                        backwardFinishedAt: resolvedMotion?.timing?.backwardFinishedAt,
                        forwardFinishedAt: resolvedMotion?.timing?.forwardFinishedAt,
                        afterMotionWaitAt: interpolated,
                        timedOut: motionTimedOut,
                        downscaleDetail: nextIndex == 0 ? lowPreparationTiming : nil,
                        usedFastScale: useFastFlowScale,
                        preVTHUDInpaint: preVTHUDInpaintApplied,
                        motionOutcome: motionOutcome)
                    let fastPanBypass: Bool
                    let shouldEvaluatePanMetrics =
                        !evaluatedPanMetrics
                        && (resolvedMotion?.backward != nil || nextIndex == phases.count - 1)
                    if shouldEvaluatePanMetrics {
                        evaluatedPanMetrics = true
                        let needsMetrics = isFastPanGuardEnabled || hybrid.supportsAdaptiveFlowScale
                        let panMetrics: FastPanGuard.Metrics
                        if needsMetrics, let backward = resolvedMotion?.backward {
                            panMetrics = FastPanGuard.measure(
                                backwardMotion: backward, referenceSize: hybrid.motionSize)
                        } else {
                            panMetrics = FastPanGuard.Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
                        }
                        fastPanBypass = fastPanGuard.evaluate(metrics: panMetrics, enabled: isFastPanGuardEnabled)
                        adaptiveFlowScale.evaluate(
                            metrics: panMetrics, enabled: hybrid.supportsAdaptiveFlowScale,
                            preSwitched: preSwitchedFastFlowScale)
                        hybrid.recordSceneMotion(panP80: panMetrics.p80)
                        if fastPanBypass != fastPanGuardWasActive {
                            fastPanGuardWasActive = fastPanBypass
                            mailbox.mutate(generation) { $0.fastPanGuardActive = fastPanBypass }
                        }
                    } else {
                        fastPanBypass = fastPanGuard.isActive
                    }
                    let deferredRecipe: HybridPreviewRecipe?
                    let pixel: CVReadOnlyPixelBuffer
                    if fastPanBypass {
                        deferredRecipe = nil
                        pixel = phases[nextIndex] <= 0.5 ? previous.pixelBuffer : current.pixelBuffer
                        mailbox.mutate(generation) { $0.fastPanGuardFrames += 1 }
                    } else {
                        if useFastFlowScale {
                            let didPreSwitch = preSwitchedFastFlowScale && nextIndex == 0
                            mailbox.mutate(generation) {
                                $0.adaptiveFlowScaleFrames += 1
                                if didPreSwitch { $0.adaptiveFlowScalePreSwitches += 1 }
                            }
                        }
                        deferredRecipe = hybrid.makePreviewRecipe(
                            previous: previous, current: current, previousLow: activePreviousLow,
                            currentLow: activeCurrentLow, midpoint: next.frame, phase: phases[nextIndex],
                            motionField: resolvedMotion, lowSize: activeLowSize,
                            selectPreviousLow: useFastFlowScale ? previousLow1080 : nil,
                            selectCurrentLow: useFastFlowScale ? currentLow1080 : nil,
                            selectLowSize: useFastFlowScale ? hybrid.low : nil,
                            preVTHUDInpaintApplied: preVTHUDInpaintApplied)
                        if deferredRecipe != nil {
                            pixel = next.frame
                        } else {
                            pixel = try hybrid.compose(
                                previous: previous, current: current, previousLow: activePreviousLow,
                                currentLow: activeCurrentLow, midpoint: next.frame, phase: phases[nextIndex],
                                motionField: resolvedMotion,
                                sharpenStrength: (plan.spatial && PreviewImageRenderer.spatialSymmetricSharpenEnabled)
                                    ? 0 : nil,
                                stabilizesSpatialDetail: plan.spatial && multiplier == 2
                                    && plan.input == InputPreset.qhd1440.size,
                                lowSize: activeLowSize,
                                selectPreviousLow: useFastFlowScale ? previousLow1080 : nil,
                                selectCurrentLow: useFastFlowScale ? currentLow1080 : nil,
                                selectLowSize: useFastFlowScale ? hybrid.low : nil,
                                preVTHUDInpaintApplied: preVTHUDInpaintApplied)
                        }
                    }
                    let composed = mediaHostTime()
                    let generated = VideoFrame(
                        pixelBuffer: pixel, presentationTime: next.timeStamp,
                        duration: outputDuration, sequence: current.sequence, arrivalTime: current.arrivalTime,
                        windowStamp: current.windowStamp)
                    var packetFrame = packet(generated, original: previous, generated: true, plan: plan)
                    packetFrame.hybridRecipe = deferredRecipe
                    packetFrame.opticalFlowTiming = OpticalFlowTiming(
                        conversion: nil, downscale: nextIndex == 0 ? downscaled - started : 0,
                        forward: hybridTiming.vtReady, backward: hybridTiming.motionWait,
                        reconstruction: composed - interpolated, hybrid: hybridTiming)
                    emit(packetFrame)
                    hasDeliveredHybridMidpoint = true
                    nextIndex += 1
                    if let failAfterCount, let failAfterError, nextIndex >= failAfterCount {
                        throw failAfterError
                    }
                }
            }
            guard nextIndex == destinations.count else {
                throw PipelineError(
                    AppText("混合插帧未返回预期数量的生成帧", "Hybrid interpolation returned an unexpected number of frames."))
            }
        } catch {
            let canFallback =
                settings.source == .window && multiplier == 2 && nextIndex == 0
                && !(error is CancellationError)
            if !awaitedMotion {
                hybrid.cancelPendingMotionEstimation()
                _ = await motionHandle?.value
            }
            if canFallback { return false }
            throw error
        }
        if !boundedMotionWaitEnabled && !awaitedMotion { _ = await motionHandle?.value }
        return true
    }

    private func canFallbackHybridLowTo720(
        error: any Error, hybrid: HybridInterpolator, plan: ProcessingPlan
    ) -> Bool {
        guard settings.source == .captureCard,
            settings.backend == .automatic,
            plan.multiplier == 2,
            settings.hybridQuality == .hd1080,
            hybridLowHeightFallback == nil,
            !hasDeliveredHybridMidpoint,
            hybrid.low.height > Self.hybridLowFallbackHeight,
            Self.isHybridLowFallbackError(error)
        else { return false }
        guard
            let targetLow = HybridInterpolator.lowSize(
                for: plan.input, maxHeight: Self.hybridLowFallbackHeight,
                allowIdentity: hybrid1080pAllowed && plan.multiplier == 2),
            targetLow.height < hybrid.low.height
        else { return false }
        return true
    }

    static func shouldPassthroughHighRefresh(
        deltaSeconds: Double, schedulingSeconds: Double?, transportSeconds: Double,
        multiplier: Int, inputSize: VideoSize, source: InputSource, contentMode: ContentMode,
        hybridQuality: HybridQuality,
        dynamicCadenceCap: Bool = true,
        interactiveSixtyGuard: Bool = true,
        allow120HzCapture: Bool = true,
        sixtyToOneTwentyOnSixtyHz: Bool = FrameProcessor.sixtyToOneTwentyOnSixtyHzEnabled,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled
    ) -> Bool {
        guard multiplier > 1, source != .window else { return false }
        let effectiveDelta = min(deltaSeconds, schedulingSeconds ?? deltaSeconds)
        if allow120HzCapture && ContentCadence.isOneTwentyHzTransport(transportSeconds) {
            // Inside a 120 Hz container, never interpolate above 120 fps:
            // - 120 fps (1 tick): always 1× passthrough
            // - 60 fps (2 ticks): 2× runs 60→120; 3×/4× take 1× passthrough
            // - 40 fps (3 ticks): 3× runs 40→120; 4× takes 1× passthrough
            if effectiveDelta < transportSeconds * 1.45 { return true }
            let projectedFPS = Double(multiplier) / max(0.001, effectiveDelta)
            return projectedFPS > 125.0
        }
        if allow120HzCapture && ContentCadence.isSixtyHzTransport(transportSeconds) {
            if highRefreshPacing && multiplier >= 3 {
                // Keep 3× (<=45 fps) and 4× (<=33.75 fps) bounded to the 120 Hz ceiling on 59.94/60 Hz transport
                // so 60 fps menus/bursts take clean 1× passthrough instead of attempting 180/240 fps interpolation.
                return Double(multiplier) / max(0.001, effectiveDelta) > 135.0
            }
            if multiplier == 3 {
                return effectiveDelta < 1.0 / 45.0
            }
        }
        guard dynamicCadenceCap, multiplier == 2,
            contentMode == .automatic || interactiveSixtyGuard
        else { return false }
        guard ContentCadence.isSixtyHzTransport(transportSeconds) else { return false }
        let isSixtyFPSContent =
            deltaSeconds < transportSeconds * 1.45
            || (schedulingSeconds.map { $0 < transportSeconds * 1.45 } ?? false)
        guard isSixtyFPSContent else { return false }
        // Optional 60→120 (2×) on 60 Hz capture formats when explicitly opted in on fast720 or <= 1080p.
        if allow120HzCapture && sixtyToOneTwentyOnSixtyHz
            && (hybridQuality == .fast720 || inputSize.pixels <= InputPreset.hd1080.size.pixels)
        {
            return false
        }
        return true
    }

    private func shouldPassthroughHarmonicSixty(
        delta: CMTime, schedulingInterval: CMTime?, transportDuration: CMTime, plan: ProcessingPlan
    ) -> Bool {
        Self.shouldPassthroughHighRefresh(
            deltaSeconds: delta.seconds, schedulingSeconds: schedulingInterval?.seconds,
            transportSeconds: transportDuration.seconds, multiplier: plan.multiplier,
            inputSize: plan.input, source: settings.source, contentMode: settings.contentMode,
            hybridQuality: settings.hybridQuality, dynamicCadenceCap: dynamicCadenceCapEnabled,
            interactiveSixtyGuard: interactiveSixtyGuardEnabled, allow120HzCapture: allow120HzCapture,
            sixtyToOneTwentyOnSixtyHz: SixtyToOneTwentyPolicy.isEnabled(for: settings),
            highRefreshPacing: highRefreshPacingEnabled)
    }

    private func emitPassthrough(
        _ frame: VideoFrame, duration: CMTime, anchor: Double, plan: ProcessingPlan,
        countAsPassthrough: Bool = true, activatePassthrough: Bool = true,
        emit: @escaping @Sendable (PresentationFrame) -> Void
    ) {
        var video = frame.timed(at: frame.presentationTime, duration: duration)
        video.contentRect = frame.contentRect
        let ready = mediaHostTime()
        let audioDelayFloor =
            settings.source == .captureCard && settings.audioEnabled
            ? settings.presentationMode.audioVideoDelayFloor(
                multiplier: plan.multiplier, contentInterval: duration.seconds) : 0
        var timing = presentation.passthroughFrame(
            sequence: frame.sequence, pts: video.presentationTime.seconds, anchor: anchor,
            outputInterval: duration.seconds, bufferedFrames: settings.presentationMode.bufferedFrames,
            now: ready, activatePassthrough: activatePassthrough, compactColdDelay: interactiveSixtyGuardEnabled,
            minimumDelayFloor: audioDelayFloor)
        if settings.source == .captureCard, settings.audioEnabled {
            timing = timing.allowingAudioPlayback(pts: video.presentationTime.seconds, mode: settings.presentationMode)
        }
        if countAsPassthrough {
            mailbox.mutate(generation) {
                $0.passthroughFrames += 1
                $0.activeEffectiveMultiplier = 1
            }
        }
        emit(
            PresentationFrame(
                generation: generation, video: video, original: frame, generated: false,
                outputSize: plan.output, spatial: plan.spatial, presentationDelay: timing.pair.delay,
                displayIntervalHint: nil, readyTime: ready, timing: timing))
    }

    static func learnsCaptureBursts(
        settings: SessionDraft, multiplier: Int,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled
    ) -> Bool {
        guard settings.source == .captureCard && settings.presentationMode == .responsive else { return false }
        return highRefreshPacing ? multiplier >= 2 : multiplier == 2
    }

    private func beginPair(_ frame: VideoFrame, anchor: Double, interval: Double, plan: ProcessingPlan) {
        let learnsCaptureBursts = Self.learnsCaptureBursts(
            settings: settings, multiplier: plan.multiplier, highRefreshPacing: highRefreshPacingEnabled)
        let now = mediaHostTime()
        let presentationMiss =
            (presentation.usesDecoupledPlayoutBound && learnsCaptureBursts)
            ? mailbox.latestTargetPresentationMiss(for: generation) : nil
        let precomputeHeadroom =
            (LivePresentationController.asyncPrecomputeHeadroomEnabled && plan.multiplier > 1)
            ? (hybrid?.precomputeGPUHeadroomSeconds ?? 0) : 0
        activePair = presentation.beginPair(
            sequence: frame.sequence, pts: frame.presentationTime.seconds, anchor: anchor,
            interval: interval, multiplier: plan.multiplier,
            bufferedFrames: settings.presentationMode.bufferedFrames, now: now,
            learnsCaptureBursts: learnsCaptureBursts,
            targetPresentationMissCount: presentationMiss?.count ?? 0,
            lastTargetPresentationMissAt: presentationMiss?.at ?? 0,
            precomputeGPUHeadroom: precomputeHeadroom)
        let effectiveMultiplier = (activePair?.evaluate == false || activePair?.probe == true) ? 1 : plan.multiplier
        mailbox.mutate(generation) {
            if $0.activeEffectiveMultiplier != effectiveMultiplier {
                $0.activeEffectiveMultiplier = effectiveMultiplier
            }
        }
    }

    private func packet(
        _ video: VideoFrame, original: VideoFrame, generated: Bool, plan: ProcessingPlan,
        displayIntervalOverride: Double? = nil
    ) -> PresentationFrame {
        var video = video
        video.contentRect = original.contentRect
        let displayInterval: Double?
        if let displayIntervalOverride {
            displayInterval = displayIntervalOverride
        } else if settings.source == .window {
            let fixedInterval = settings.windowSampling.duration.map { $0.seconds / Double(plan.multiplier) }
            displayInterval = fixedInterval ?? (usesStableWindowCadence ? activePair?.outputInterval : nil)
        } else {
            displayInterval = nil
        }
        let ready = mediaHostTime()
        var timing: LiveFrameTiming?
        if var pair = activePair {
            timing = pair.frame(
                pts: video.presentationTime.seconds, ready: ready,
                bufferedFrames: settings.presentationMode.bufferedFrames)
            activePair = pair
        } else {
            let interval = max(0.001, video.duration.seconds * Double(plan.multiplier))
            let pair = LivePairTiming(
                sequence: video.sequence, sourcePTS: video.presentationTime.seconds, anchor: video.arrivalTime,
                interval: interval, multiplier: plan.multiplier, probe: false, evaluate: false,
                bootstrap: false, delay: 0)
            timing = LiveFrameTiming(
                pair: pair, deadline: ready, requiredDelay: ready - video.arrivalTime,
                queuePolicy: plan.multiplier == 1 ? .latest : .ordered)
        }
        if settings.source == .captureCard, settings.audioEnabled {
            timing = timing?.allowingAudioPlayback(pts: video.presentationTime.seconds, mode: settings.presentationMode)
        }
        return PresentationFrame(
            generation: generation, video: video, original: original,
            generated: generated, outputSize: plan.output, spatial: plan.spatial,
            presentationDelay: timing.map { $0.immediate ? 0 : $0.pair.delay } ?? 0,
            displayIntervalHint: displayInterval, readyTime: ready, timing: timing)
    }
    private func prepareVTSource(_ frame: VideoFrame, pool: PixelBufferPool) throws -> VideoFrame {
        if zeroCopyVTInputEnabled, canReuseVTSource(frame, pool: pool) {
            return frame
        }
        return try converter.convert(frame, pool: pool, preserveHDR10: preservesFlowHDR10)
    }

    private func canReuseVTSource(_ frame: VideoFrame, pool: PixelBufferPool) -> Bool {
        guard frame.size == pool.size else { return false }
        let alignment = max(1, sourceRowAlignment)
        return frame.pixelBuffer.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetIOSurface(pixel) != nil,
                CVPixelBufferGetPixelFormatType(pixel) == pool.format,
                CVPixelBufferGetWidth(pixel) == pool.size.width,
                CVPixelBufferGetHeight(pixel) == pool.size.height
            else { return false }
            let isHDR10 = PixelConverter.isHDR10PQ(pixel)
            if isHDR10 && !preservesFlowHDR10 { return false }
            if pool.format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
                guard CVPixelBufferGetPlaneCount(pixel) == 2,
                    CVPixelBufferGetWidthOfPlane(pixel, 0) == pool.size.width,
                    CVPixelBufferGetHeightOfPlane(pixel, 0) == pool.size.height,
                    CVPixelBufferGetWidthOfPlane(pixel, 1) == pool.size.width / 2,
                    CVPixelBufferGetHeightOfPlane(pixel, 1) == pool.size.height / 2,
                    CVPixelBufferGetBytesPerRowOfPlane(pixel, 0).isMultiple(of: alignment),
                    CVPixelBufferGetBytesPerRowOfPlane(pixel, 1).isMultiple(of: alignment)
                else { return false }
                if isHDR10 { return true }
                guard let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil),
                    CFEqual(colorSpace, PixelConverter.rec709),
                    (CVBufferCopyAttachment(pixel, kCVImageBufferYCbCrMatrixKey, nil) as? String)
                        == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String
                else { return false }
                return true
            }
            guard pool.format == kCVPixelFormatType_32BGRA,
                CVPixelBufferGetBytesPerRow(pixel).isMultiple(of: alignment)
            else { return false }
            if isHDR10 { return true }
            if let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil),
                CFEqual(colorSpace, PixelConverter.rec709)
            {
                return true
            }
            return false
        }
    }

    private func vtFrame(_ frame: VideoFrame) throws -> VTFrameProcessorFrame {
        var output: VTFrameProcessorFrame?
        frame.pixelBuffer.withUnsafeBuffer {
            output = VTFrameProcessorFrame(buffer: $0, presentationTimeStamp: frame.presentationTime)
        }
        guard let output else {
            throw PipelineError(AppText("处理器无法包装输入缓冲", "The frame processor could not wrap the input buffer."))
        }
        return output
    }

    func reconfigure(to next: SessionDraft) async {
        guard next != settings else { return }
        resetting = true
        if let inFlight { _ = try? await inFlight.value }
        inFlight = nil
        let onlyPresentationOrDisplayPolicy =
            settings.contentMode == next.contentMode && settings.interpolation == next.interpolation
            && settings.backend == next.backend && settings.hybridQuality == next.hybridQuality
            && settings.upscaling == next.upscaling && settings.outputPreset == next.outputPreset
            && settings.allowSixtyToOneTwenty == next.allowSixtyToOneTwenty
        let spatialOrOutputChanged =
            settings.upscaling != next.upscaling || settings.outputPreset != next.outputPreset
        let onlySpatialOrPresentationPolicy =
            spatialHotToggleEnabled
            && settings.contentMode == next.contentMode && settings.interpolation == next.interpolation
            && settings.backend == next.backend && settings.hybridQuality == next.hybridQuality
            && settings.allowSixtyToOneTwenty == next.allowSixtyToOneTwenty
        let presentationModeChanged = settings.presentationMode != next.presentationMode
        settings = next
        usesStableWindowCadence = next.usesStableWindowCadence
        if !isFastPanGuardEnabled {
            fastPanGuard.reset()
            adaptiveFlowScale.reset()
            fastPanPreSwitch.reset()
            if fastPanGuardWasActive {
                fastPanGuardWasActive = false
                mailbox.mutate(generation) { $0.fastPanGuardActive = false }
            }
        }
        let referencePQOverride: Bool? = next.hdrDisplayStyle == .reference ? true : nil
        hybrid?.hdr10ReferencePQOverride = referencePQOverride
        flowInterpolator?.hdr10ReferencePQOverride = referencePQOverride
        if onlyPresentationOrDisplayPolicy {
            if presentationModeChanged {
                presentation.resetTiming(retainingReadinessAt: nil)
                mailbox.mutate(generation) { $0.phaseSamples = presentation.sampleCount }
            }
            resetting = false
            return
        }
        if onlySpatialOrPresentationPolicy, spatialOrOutputChanged, let currentPlan = plan,
            let updatedPlan = try? ProcessingPlan.make(size: currentPlan.input, settings: next),
            updatedPlan.backend == currentPlan.backend,
            updatedPlan.multiplier == currentPlan.multiplier
        {
            plan = updatedPlan
            if presentationModeChanged {
                presentation.resetTiming(retainingReadinessAt: nil)
                mailbox.mutate(generation) { $0.phaseSamples = presentation.sampleCount }
            }
            if hybrid == nil && flowInterpolator == nil {
                mailbox.mutate(generation) { $0.backend = updatedPlan.title }
            }
            resetting = false
            return
        }
        processor?.endSession()
        processor = nil
        flowInterpolator = nil
        hybrid?.endSessions()
        hybrid = nil
        previous = nil
        plan = nil
        submittedPair = false
        consecutiveTransientVTErrors = 0
        hybridLowHeightFallback = nil
        hybridLowFallbackFromSize = nil
        hybridLowFallbackCount = 0
        hasDeliveredHybridMidpoint = false
        presentation = LivePresentationController(highRefreshPacing: highRefreshPacingEnabled)
        activePair = nil
        fastPanGuard.reset()
        fastPanGuardWasActive = false
        adaptiveFlowScale.reset()
        thermalOverload.reset()
        fastPanPreSwitch.reset()
        sourcePool = nil
        sourceRowAlignment = 1
        destinationPool = nil
        readOnlyOutputPool = nil
        resetting = false
    }

    func reset() async {
        resetting = true
        if let inFlight { _ = try? await inFlight.value }
        inFlight = nil
        processor?.endSession()
        processor = nil
        flowInterpolator = nil
        hybrid?.endSessions()
        hybrid = nil
        previous = nil
        plan = nil
        consecutiveTransientVTErrors = 0
        hybridLowHeightFallback = nil
        hybridLowFallbackFromSize = nil
        hybridLowFallbackCount = 0
        hasDeliveredHybridMidpoint = false
        presentation = LivePresentationController(highRefreshPacing: highRefreshPacingEnabled)
        activePair = nil
        fastPanGuard.reset()
        fastPanGuardWasActive = false
        adaptiveFlowScale.reset()
        thermalOverload.reset()
        fastPanPreSwitch.reset()
        sourcePool = nil
        sourceRowAlignment = 1
        destinationPool = nil
        readOnlyOutputPool = nil
        resetting = false
    }
}
