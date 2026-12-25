import CoreMedia
import Foundation

enum BuildFeatures {
    #if PLAYGLIDE_DEVELOPMENT
        static let developmentTools = true
    #else
        static let developmentTools = false
    #endif

    /// Developer-only controls (built-in test patterns, raw engine selectors, diagnostics sheet) remain hidden
    /// in the consumer UI unless explicitly requested via `PLAYGLIDE_DEV_UI=1`.
    static let developerUI =
        developmentTools && ProcessInfo.processInfo.environment["PLAYGLIDE_DEV_UI"] == "1"
}

struct SessionDraft: Sendable, Equatable {
    var source: InputSource = .captureCard
    var deviceID = ""
    var formatID = ""
    var colorMode: InputColorMode = .automatic
    var hdrDisplayStyle: HDRDisplayStyle = .defaultStyle
    var systemHDRPolicy: SystemHDRPolicy = .fullscreen
    var audioEnabled = false
    // Empty selects the chosen video device's own audio ports, never the default microphone.
    var audioDeviceID = ""
    var windowSelectionID: UUID?
    var windowSampling: WindowSamplingRate = .fps30
    var windowPreset: InputPreset = .qhd1440
    var windowResolution: WindowResolutionMode = .nativePixels
    var windowHDR = false
    var inputPreset: InputPreset = .hd1080
    var testSignal: TestSignal = .game30over60
    var contentMode: ContentMode = .automatic
    var interpolation: InterpolationStrategy = .double
    var backend: ProcessingBackend = .automatic
    var hybridQuality: HybridQuality = .hd1080
    var upscaling: UpscalingStrategy = .off
    var outputPreset: OutputPreset = .double
    var presentationMode: PresentationMode = .responsive
    var powerPreference: InterpolationPowerPreference = .lowLatency
    var fastPanGuardEnabled = false
    var rcasSharpness: Double = 0
    var allowSixtyToOneTwenty = false

    var isAvailableInBuild: Bool {
        if BuildFeatures.developmentTools { return true }
        guard backend == .automatic else { return false }
        switch source {
        case .captureCard:
            return interpolation == .off || interpolation == .double || interpolation == .triple
                || (LivePresentationController.highRefreshPacingEnabled && interpolation == .quadruple)
        case .window:
            return interpolation == .off || interpolation == .double
        case .testPattern:
            return false
        }
    }

    /// Tolerates WindowServer `SCStream` callback jitter (`±0.5` content period) when capturing windows in
    /// `.automatic` callback mode (`PLAYGLIDE_WINDOW_CADENCE=strict` or `=0` restores legacy strict cadence for ABBA).
    static let stableWindowCadenceEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["PLAYGLIDE_WINDOW_CADENCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw != "strict" && raw != "0"
    }()

    var usesStableWindowCadence: Bool {
        source == .window && windowSampling == .automatic && contentMode == .automatic && interpolation == .double
            && Self.stableWindowCadenceEnabled
    }

    func preservesRepeatedTransportCadence(
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled
    ) -> Bool {
        let supportedMultiplier = highRefreshPacing ? interpolation.rawValue >= 2 : interpolation == .double
        return contentMode == .automatic && supportedMultiplier && presentationMode == .responsive
            && (source == .captureCard || (source == .testPattern && testSignal.repeats == 2))
    }

    var preservesRepeatedTransportCadence: Bool { preservesRepeatedTransportCadence() }

    /// True when switching to `next` changes any setting relevant to the active input source.
    /// Background capture-card discovery updating `deviceID`/`formatID` while running a window
    /// or test-pattern session must not flag the running configuration as stale.
    func hasRelevantChanges(comparedTo other: SessionDraft) -> Bool {
        guard self != other else { return false }
        guard source == other.source else { return true }
        let processingDiffers =
            contentMode != other.contentMode || interpolation != other.interpolation
            || backend != other.backend || hybridQuality != other.hybridQuality
            || upscaling != other.upscaling || outputPreset != other.outputPreset
            || presentationMode != other.presentationMode || powerPreference != other.powerPreference
            || fastPanGuardEnabled != other.fastPanGuardEnabled
            || allowSixtyToOneTwenty != other.allowSixtyToOneTwenty
        if processingDiffers { return true }
        switch source {
        case .captureCard:
            return deviceID != other.deviceID || formatID != other.formatID
                || colorMode != other.colorMode || hdrDisplayStyle != other.hdrDisplayStyle
                || systemHDRPolicy != other.systemHDRPolicy || audioEnabled != other.audioEnabled
                || audioDeviceID != other.audioDeviceID
        case .window:
            return windowSelectionID != other.windowSelectionID || windowSampling != other.windowSampling
                || windowPreset != other.windowPreset || windowResolution != other.windowResolution
                || windowHDR != other.windowHDR
                || (windowHDR && (hdrDisplayStyle != other.hdrDisplayStyle || systemHDRPolicy != other.systemHDRPolicy))
        case .testPattern:
            return inputPreset != other.inputPreset || testSignal != other.testSignal
        }
    }

    /// True when switching to `next` only changes processing/presentation parameters and can
    /// reconfigure `FrameProcessor` in place without restarting capture or HDMI audio.
    func canHotReconfigure(to next: SessionDraft, enabled: Bool = true) -> Bool {
        guard enabled, hasRelevantChanges(comparedTo: next) else { return false }
        guard source == next.source else { return false }
        switch source {
        case .captureCard:
            return deviceID == next.deviceID && formatID == next.formatID
                && colorMode == next.colorMode && audioEnabled == next.audioEnabled
                && audioDeviceID == next.audioDeviceID
        case .window:
            return windowSelectionID == next.windowSelectionID && windowSampling == next.windowSampling
                && windowPreset == next.windowPreset && windowResolution == next.windowResolution
                && windowHDR == next.windowHDR
        case .testPattern:
            return inputPreset == next.inputPreset && testSignal == next.testSignal
        }
    }
}

struct AudioPlaybackControls: Sendable, Equatable, Codable {
    static let minOffsetMilliseconds = -40.0
    static let maxOffsetMilliseconds = 150.0

    var volume: Float = 1.0
    var muted = false
    /// Positive delays audio relative to video; negative advances audio within buffered headroom.
    var offsetMilliseconds: Double = 0.0
    /// CoreAudio output device UID; empty follows macOS system default output.
    var outputDeviceID = ""

    init(volume: Float = 1.0, muted: Bool = false, offsetMilliseconds: Double = 0.0, outputDeviceID: String = "") {
        self.volume = volume
        self.muted = muted
        self.offsetMilliseconds = offsetMilliseconds
        self.outputDeviceID = outputDeviceID
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        volume = (try? container.decodeIfPresent(Float.self, forKey: .volume)) ?? 1.0
        muted = (try? container.decodeIfPresent(Bool.self, forKey: .muted)) ?? false
        offsetMilliseconds = (try? container.decodeIfPresent(Double.self, forKey: .offsetMilliseconds)) ?? 0.0
        outputDeviceID = (try? container.decodeIfPresent(String.self, forKey: .outputDeviceID)) ?? ""
    }

    var clampedVolume: Float {
        volume.isFinite ? min(1, max(0, volume)) : 1
    }
    var clampedOffsetMilliseconds: Double {
        offsetMilliseconds.isFinite
            ? min(Self.maxOffsetMilliseconds, max(Self.minOffsetMilliseconds, offsetMilliseconds)) : 0
    }
    var offsetSeconds: Double { clampedOffsetMilliseconds / 1000 }
    var normalizedOutputDeviceID: String { outputDeviceID.trimmingCharacters(in: .whitespacesAndNewlines) }
}

struct SessionPreferences: Sendable, Equatable, Codable {
    static let storageKey = "com.eliosxie.PlayGlide.sessionPreferences.v1"

    var source: InputSource = .captureCard
    var deviceID = ""
    var formatID = ""
    var preferredFormatByDeviceID: [String: String] = [:]
    var colorMode: InputColorMode = .automatic
    var hdrDisplayStyle: HDRDisplayStyle = .defaultStyle
    var systemHDRPolicy: SystemHDRPolicy = .fullscreen
    var audioEnabled = false
    var audioDeviceID = ""
    var contentMode: ContentMode = .automatic
    var interpolation: InterpolationStrategy = .double
    var backend: ProcessingBackend = .automatic
    var hybridQuality: HybridQuality = .hd1080
    var upscaling: UpscalingStrategy = .off
    var outputPreset: OutputPreset = .double
    var presentationMode: PresentationMode = .responsive
    var powerPreference: InterpolationPowerPreference = .lowLatency
    var fastPanGuardEnabled = false
    var rcasSharpness: Double = 0
    var allowSixtyToOneTwenty = false
    var audioControls = AudioPlaybackControls()

    init() {}

    init(
        draft: SessionDraft, audioControls: AudioPlaybackControls,
        preferredDeviceID: String? = nil, preferredFormatByDeviceID: [String: String] = [:]
    ) {
        // Window sharing sessions do not persist across launches.
        source = draft.source == .window ? .captureCard : draft.source
        let savedDeviceID =
            !draft.deviceID.isEmpty ? draft.deviceID : (preferredDeviceID ?? "")
        var savedFormats = preferredFormatByDeviceID
        if !draft.deviceID.isEmpty, !draft.formatID.isEmpty {
            savedFormats[draft.deviceID] = draft.formatID
        }
        deviceID = savedDeviceID
        formatID = !draft.formatID.isEmpty ? draft.formatID : (savedFormats[savedDeviceID] ?? "")
        self.preferredFormatByDeviceID = savedFormats
        colorMode = draft.colorMode
        hdrDisplayStyle = draft.hdrDisplayStyle
        systemHDRPolicy = draft.systemHDRPolicy
        audioEnabled = draft.audioEnabled
        audioDeviceID = draft.audioDeviceID
        contentMode = draft.contentMode
        interpolation = draft.interpolation
        backend = draft.backend
        hybridQuality = draft.hybridQuality
        upscaling = draft.upscaling
        outputPreset = draft.outputPreset
        presentationMode = draft.presentationMode
        powerPreference = draft.powerPreference
        fastPanGuardEnabled = draft.fastPanGuardEnabled
        rcasSharpness = RCASSharpnessPolicy.clamped(draft.rcasSharpness)
        allowSixtyToOneTwenty = draft.allowSixtyToOneTwenty
        self.audioControls = AudioPlaybackControls(
            volume: audioControls.clampedVolume,
            muted: audioControls.muted,
            offsetMilliseconds: audioControls.clampedOffsetMilliseconds,
            outputDeviceID: audioControls.normalizedOutputDeviceID)
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        source = (try? container.decodeIfPresent(InputSource.self, forKey: .source)) ?? .captureCard
        deviceID = (try? container.decodeIfPresent(String.self, forKey: .deviceID)) ?? ""
        formatID = (try? container.decodeIfPresent(String.self, forKey: .formatID)) ?? ""
        preferredFormatByDeviceID =
            (try? container.decodeIfPresent([String: String].self, forKey: .preferredFormatByDeviceID)) ?? [:]
        if !deviceID.isEmpty, !formatID.isEmpty, preferredFormatByDeviceID[deviceID] == nil {
            preferredFormatByDeviceID[deviceID] = formatID
        }
        colorMode = (try? container.decodeIfPresent(InputColorMode.self, forKey: .colorMode)) ?? .sdrRec709
        hdrDisplayStyle =
            (try? container.decodeIfPresent(HDRDisplayStyle.self, forKey: .hdrDisplayStyle))
            ?? HDRDisplayStyle.defaultStyle
        systemHDRPolicy =
            (try? container.decodeIfPresent(SystemHDRPolicy.self, forKey: .systemHDRPolicy)) ?? .fullscreen
        audioEnabled = (try? container.decodeIfPresent(Bool.self, forKey: .audioEnabled)) ?? false
        audioDeviceID = (try? container.decodeIfPresent(String.self, forKey: .audioDeviceID)) ?? ""
        contentMode = (try? container.decodeIfPresent(ContentMode.self, forKey: .contentMode)) ?? .automatic
        interpolation = (try? container.decodeIfPresent(InterpolationStrategy.self, forKey: .interpolation)) ?? .double
        backend = (try? container.decodeIfPresent(ProcessingBackend.self, forKey: .backend)) ?? .automatic
        hybridQuality = (try? container.decodeIfPresent(HybridQuality.self, forKey: .hybridQuality)) ?? .hd1080
        upscaling = (try? container.decodeIfPresent(UpscalingStrategy.self, forKey: .upscaling)) ?? .off
        outputPreset = (try? container.decodeIfPresent(OutputPreset.self, forKey: .outputPreset)) ?? .double
        presentationMode =
            (try? container.decodeIfPresent(PresentationMode.self, forKey: .presentationMode)) ?? .responsive
        powerPreference =
            (try? container.decodeIfPresent(InterpolationPowerPreference.self, forKey: .powerPreference)) ?? .lowLatency
        fastPanGuardEnabled =
            (try? container.decodeIfPresent(Bool.self, forKey: .fastPanGuardEnabled)) ?? false
        rcasSharpness = RCASSharpnessPolicy.clamped(
            (try? container.decodeIfPresent(Double.self, forKey: .rcasSharpness)) ?? 0)
        allowSixtyToOneTwenty =
            (try? container.decodeIfPresent(Bool.self, forKey: .allowSixtyToOneTwenty)) ?? false
        audioControls =
            (try? container.decodeIfPresent(AudioPlaybackControls.self, forKey: .audioControls))
            ?? AudioPlaybackControls()
    }

    func apply(to draft: inout SessionDraft) {
        draft.source = BuildFeatures.developmentTools && source != .window ? source : .captureCard
        draft.deviceID = deviceID
        draft.formatID = formatID
        draft.colorMode = colorMode
        draft.hdrDisplayStyle = hdrDisplayStyle
        draft.systemHDRPolicy = systemHDRPolicy
        draft.audioEnabled = audioEnabled
        draft.audioDeviceID = audioDeviceID
        draft.contentMode = contentMode
        let unsupportedMultiplier =
            !BuildFeatures.developmentTools && !LivePresentationController.highRefreshPacingEnabled
            && interpolation == .quadruple
        draft.interpolation = unsupportedMultiplier ? .double : interpolation
        draft.backend = BuildFeatures.developmentTools ? backend : .automatic
        draft.hybridQuality = hybridQuality
        draft.upscaling = upscaling
        draft.outputPreset = outputPreset
        draft.presentationMode = presentationMode
        draft.powerPreference = powerPreference
        draft.fastPanGuardEnabled = fastPanGuardEnabled
        draft.rcasSharpness = RCASSharpnessPolicy.clamped(rcasSharpness)
        draft.allowSixtyToOneTwenty = allowSixtyToOneTwenty
    }

    static func load(from defaults: UserDefaults) -> Self? {
        guard let data = defaults.data(forKey: storageKey) else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }

    static func save(
        draft: SessionDraft, audioControls: AudioPlaybackControls,
        preferredDeviceID: String? = nil, preferredFormatByDeviceID: [String: String] = [:],
        to defaults: UserDefaults
    ) {
        let snapshot = Self(
            draft: draft, audioControls: audioControls,
            preferredDeviceID: preferredDeviceID, preferredFormatByDeviceID: preferredFormatByDeviceID)
        guard let data = try? JSONEncoder().encode(snapshot) else { return }
        defaults.set(data, forKey: storageKey)
    }
}

enum PresentationMode: String, CaseIterable, Identifiable, Sendable, Codable {
    case responsive, steady
    var id: Self { self }
    var title: AppText { self == .responsive ? AppText("低延迟", "Low Latency") : AppText("平稳优先", "Steady Playback") }
    var bufferedFrames: Double { self == .responsive ? 1 : 2 }
    /// Lowers responsive 1× passthrough audio floor (8 → 0 ms) and 60→120 floor (22 → 16 ms) when
    /// `PLAYGLIDE_AUDIO_STEADY_HEADROOM` is active (`PLAYGLIDE_FAST_1X_AUDIO_FLOOR=0` restores legacy parity).
    static let fastAudioDelayFloorEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_FAST_1X_AUDIO_FLOOR"] != "0"
    var audioVideoDelayFloor: Double { audioVideoDelayFloor(multiplier: 2) }
    func audioVideoDelayFloor(
        multiplier: Int,
        fastPassthrough: Bool = true,
        contentInterval: Double? = nil,
        compactAudioFloor: Bool =
            PresentationMode.fastAudioDelayFloorEnabled && AudioSyncController.steadyHeadroomEnabled
    ) -> Double {
        guard self == .responsive else { return 0.08 }
        if multiplier >= 4 { return 0.03 }
        if multiplier == 3 { return 0.025 }
        if multiplier <= 1, fastPassthrough {
            return compactAudioFloor ? 0.0 : 0.008
        }
        if compactAudioFloor, multiplier == 2,
            let contentInterval, contentInterval.isFinite, contentInterval > 0, contentInterval < 0.022
        {
            return 0.016
        }
        return 0.022
    }
    func refreshRate(outputInterval: Double, maximumFPS: Float) -> Float {
        let maximum = maximumFPS.isFinite && maximumFPS >= 1 ? maximumFPS : 60
        guard self == .steady else { return maximum }
        let output = outputInterval.isFinite && outputInterval > 0 ? Float(1 / outputInterval) : 60
        return min(maximum, output)
    }
}

enum InterpolationPowerPreference: String, CaseIterable, Identifiable, Sendable, Codable {
    case lowLatency, powerSaving
    var id: Self { self }
    var title: AppText {
        switch self {
        case .lowLatency: AppText("低延迟优先（保持性能状态）", "Low Latency (Performance Hold)")
        case .powerSaving: AppText("省电优先（关闭帧间忙等）", "Power Saving (No Idle Spin)")
        }
    }
    var allowsPerformanceHold: Bool { self == .lowLatency }
}

/// AMD AFMF-style visual integrity guard settings (default OFF to keep 100% full interpolated cadence;
/// `PLAYGLIDE_FAST_PAN_GUARD=1/0` overrides for A/B testing).
enum FastPanGuardPolicy {
    static let envOverride: Bool? = {
        switch ProcessInfo.processInfo.environment["PLAYGLIDE_FAST_PAN_GUARD"] {
        case "0", "off", "false": false
        case "1", "on", "true": true
        default: nil
        }
    }()

    /// Aligns FastPanGuard enter/exit thresholds (`0.068 / 0.050`) with the empirically measured
    /// 1920×1056 VT receptive-field breakdown boundary (`AdaptiveFlowScaleController`), closing the
    /// `0.068..0.075` dead zone without triggering on calm or brisk turns (`<= 0.067`).
    /// `PLAYGLIDE_FAST_PAN_ALIGN_THRESHOLD=0` restores legacy `0.075 / 0.055`.
    static let alignThresholdEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_FAST_PAN_ALIGN_THRESHOLD"] != "0"

    static func enterPanRatio(aligned: Bool = alignThresholdEnabled) -> Float {
        aligned ? 0.068 : 0.075
    }
    static func exitPanRatio(aligned: Bool = alignThresholdEnabled) -> Float {
        aligned ? 0.050 : 0.055
    }
    static var enterPanRatio: Float { enterPanRatio() }
    static var exitPanRatio: Float { exitPanRatio() }
    static let exitHoldPairs = 1

    static func isEnabled(for draft: SessionDraft) -> Bool {
        envOverride ?? draft.fastPanGuardEnabled
    }
}

/// Optional 5-tap overshoot-clamped RCAS sharpening policy (default `0` = zero-overhead OFF via
/// `previewSpecHasRCAS` function constant; `PLAYGLIDE_GLOBAL_RCAS=0..1/off` overrides for single-binary ABBA).
enum RCASSharpnessPolicy {
    static let envOverride: Float? = {
        guard
            let raw = ProcessInfo.processInfo.environment["PLAYGLIDE_GLOBAL_RCAS"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return nil }
        switch raw {
        case "0", "off", "false":
            return 0
        default:
            guard let value = Float(raw), value.isFinite else { return nil }
            return min(1, max(0, value))
        }
    }()

    /// Calibrates RCAS `textGuard` in HDR10 PQ code space using ITU-R BT.2100-2 Table 4 and
    /// ITU-R BT.2408-7 Table 1 (`203 nits = PQ 0.5807`, scaling SDR `[0.55, 0.75]` to `[0.32, 0.44]`).
    /// `PLAYGLIDE_RCAS_HDR_TEXT_GUARD=0` restores legacy `[0.55, 0.75]` thresholds for single-binary ABBA.
    static let hdrTextGuardEnabled: Bool = hdrTextGuardIsEnabled(
        envValue: ProcessInfo.processInfo.environment["PLAYGLIDE_RCAS_HDR_TEXT_GUARD"])

    static func hdrTextGuardIsEnabled(envValue: String?) -> Bool {
        envValue?.trimmingCharacters(in: .whitespacesAndNewlines) != "0"
    }

    static func clamped(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return min(1, max(0, value))
    }

    static func effectiveStrength(
        for draft: SessionDraft, envOverride: Float? = RCASSharpnessPolicy.envOverride
    ) -> Float {
        envOverride ?? Float(clamped(draft.rcasSharpness))
    }
}

/// Optional 60→120 (2×) interpolation on 60 Hz capture formats (default OFF to preserve dynamic
/// 30↔60 1× passthrough; `PLAYGLIDE_60_TO_120_ON_60HZ=1/0` overrides for single-binary ABBA).
enum SixtyToOneTwentyPolicy {
    static let envOverride: Bool? = {
        switch ProcessInfo.processInfo.environment["PLAYGLIDE_60_TO_120_ON_60HZ"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        {
        case "0", "off", "false": false
        case "1", "on", "true": true
        default: nil
        }
    }()

    static func isEnabled(
        for draft: SessionDraft, envOverride: Bool? = SixtyToOneTwentyPolicy.envOverride
    ) -> Bool {
        envOverride ?? draft.allowSixtyToOneTwenty
    }

    static func targetsHighRefresh(
        settings: SessionDraft,
        inputSize: VideoSize?,
        transportIs120Hz: Bool,
        allow120HzCapture: Bool = true,
        envOverride: Bool? = SixtyToOneTwentyPolicy.envOverride
    ) -> Bool {
        guard allow120HzCapture, settings.source != .window, settings.interpolation == .double else { return false }
        if transportIs120Hz { return true }
        guard isEnabled(for: settings, envOverride: envOverride) else { return false }
        if settings.hybridQuality == .fast720 { return true }
        return inputSize.map { $0.pixels <= InputPreset.hd1080.size.pixels } ?? true
    }
}

struct PreviewFrameRateRange: Sendable, Equatable {
    let minimum: Float
    let maximum: Float
    let preferred: Float
}

struct PreviewDisplayTiming: Sendable, Equatable {
    private static let canonicalOutputRates: [Double] = [
        24000.0 / 1001.0, 24.0, 25.0,
        30000.0 / 1001.0, 30.0,
        48000.0 / 1001.0, 48.0, 50.0,
        60000.0 / 1001.0, 60.0,
        100.0, 120000.0 / 1001.0, 120.0,
    ]

    /// Quantizes UVC nanosecond-jittered output durations to stable canonical rates (within ±0.2%) or 0.1 Hz steps
    /// so `CAMetalDisplayLink.preferredFrameRateRange` does not thrash every 500 ms during steady playback.
    static func quantizedOutputFPS(from outputInterval: Double) -> Float {
        guard outputInterval.isFinite, outputInterval > 0 else { return 60 }
        let raw = 1.0 / outputInterval
        for rate in canonicalOutputRates where abs(raw - rate) <= rate * 0.002 {
            return Float(rate)
        }
        return Float((raw * 10.0).rounded() / 10.0)
    }

    var outputInterval = 1.0 / 60
    var mode: PresentationMode = .steady
    var prefersLateSelection = false
    var maximumFPS: Float = 120
    var supportsVariableRefreshRate = true

    func frameRateRange(
        vrrHarmonicPacing: Bool = true
    ) -> PreviewFrameRateRange {
        let maximum = maximumFPS.isFinite && maximumFPS >= 1 ? maximumFPS : 60
        let legacyTarget = mode.refreshRate(outputInterval: outputInterval, maximumFPS: maximum)
        guard vrrHarmonicPacing, mode == .responsive else {
            return PreviewFrameRateRange(
                minimum: legacyTarget, maximum: max(legacyTarget, maximum), preferred: legacyTarget)
        }
        // On fixed-refresh high-refresh panels (e.g. fixed 100/144 Hz), keep full refresh so QuartzCore
        // does not drop physical scanout callbacks in software to synthesize a non-divisor preferred rate.
        guard supportsVariableRefreshRate else {
            return PreviewFrameRateRange(minimum: maximum, maximum: maximum, preferred: maximum)
        }
        let rawOutput = Self.quantizedOutputFPS(from: outputInterval)
        let outputFPS = min(maximum, max(24, rawOutput))
        let ratio = maximum / outputFPS
        let nearestMultiple = max(Float(1), ratio.rounded())
        let isNearHarmonic = abs(ratio - nearestMultiple) <= 0.025
        // Preserve verified fixed-refresh behavior on 120 Hz and 60 Hz harmonic panels.
        if isNearHarmonic || maximum <= outputFPS * 1.05 {
            return PreviewFrameRateRange(minimum: maximum, maximum: maximum, preferred: maximum)
        }
        let harmonic = max(outputFPS, floor(maximum / outputFPS) * outputFPS)
        return PreviewFrameRateRange(minimum: outputFPS, maximum: maximum, preferred: min(maximum, harmonic))
    }

    var frameRateRange: PreviewFrameRateRange { frameRateRange() }

    var requestedFPS: Float { frameRateRange.preferred }

    func usesLateSelection(
        vrrHarmonicPacing: Bool = true
    ) -> Bool {
        let minimumFPS: Float = vrrHarmonicPacing ? 59 : 120
        return prefersLateSelection && mode == .responsive && maximumFPS >= minimumFPS
    }

    var lateSelection: Bool { usesLateSelection() }

    static func prefersLateSelection(
        for interpolation: InterpolationStrategy?, inputSize: VideoSize?,
        fastPassthrough: Bool = true
    ) -> Bool {
        guard let interpolation, PreviewLateSelection.configured.applies(to: inputSize) else { return false }
        return fastPassthrough || interpolation == .double
    }
}

enum WindowSamplingRate: String, CaseIterable, Identifiable, Sendable {
    case fps30, fractional, automatic
    var id: Self { self }
    var title: AppText {
        switch self {
        case .fps30: AppText("30 fps 视频 · 定时采样", "30 fps Video · Fixed Sampling")
        case .fractional: AppText("29.97 fps 视频 · 定时采样", "29.97 fps Video · Fixed Sampling")
        case .automatic: AppText("按窗口回调 · 实验", "Window Updates · Experimental")
        }
    }
    var duration: CMTime? {
        switch self {
        case .fps30: CMTime(value: 1, timescale: 30)
        case .fractional: CMTime(value: 1001, timescale: 30000)
        case .automatic: nil
        }
    }
}

enum InputSource: String, CaseIterable, Identifiable, Sendable, Codable {
    case captureCard, testPattern, window
    var id: Self { self }
    var title: AppText {
        switch self {
        case .captureCard: AppText("采集卡", "Capture Card")
        case .testPattern: AppText("动态测试源 · 无需采集卡", "Built-In Test Pattern")
        case .window: AppText("网页 / 窗口 · 实验", "Web / Window · Experimental")
        }
    }
}

enum InputColorMode: String, CaseIterable, Identifiable, Sendable, Codable {
    case sdrRec709, hdr10PQ, automatic
    var id: Self { self }
    var title: AppText {
        switch self {
        case .sdrRec709: "SDR · Rec.709"
        case .hdr10PQ: "HDR10 · BT.2020 PQ"
        case .automatic: AppText("自动识别（跟随信号 SDR / HDR10）", "Auto (SDR / HDR10)")
        }
    }
}

enum HDRDisplayStyle: String, CaseIterable, Identifiable, Sendable, Codable {
    /// Use strict ITU-R BT.2100 PQ Y'CbCr → R'G'B' decode without shadow gamma crush or chroma boost
    /// (`PLAYGLIDE_HDR10_REFERENCE_PQ=1` selects `.reference` by default).
    static let defaultStyle: Self =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HDR10_REFERENCE_PQ"] == "1" ? .reference : .enhanced

    case enhanced, reference
    var id: Self { self }
    var title: AppText {
        switch self {
        case .enhanced: AppText("增强对比（默认）", "Enhanced Contrast (Default)")
        case .reference: AppText("精准参考（BT.2100 PQ）", "Reference (BT.2100 PQ)")
        }
    }
}

enum SystemHDRPolicy: String, CaseIterable, Identifiable, Sendable, Codable {
    case fullscreen, session, manual
    var id: Self { self }
    var title: AppText {
        switch self {
        case .fullscreen: AppText("全屏时自动开启（退出恢复 SDR）", "Enable in Fullscreen")
        case .session: AppText("采集时自动开启（停止恢复 SDR）", "Enable During Capture")
        case .manual: AppText("手动（不修改系统设置）", "Manual (Use System Setting)")
        }
    }
}

enum InputPreset: String, CaseIterable, Identifiable, Sendable {
    case hd720, hd1080, qhd1440, uhd4K
    var id: Self { self }
    var size: VideoSize {
        switch self {
        case .hd720: VideoSize(width: 1280, height: 720)
        case .hd1080: VideoSize(width: 1920, height: 1080)
        case .qhd1440: VideoSize(width: 2560, height: 1440)
        case .uhd4K: VideoSize(width: 3840, height: 2160)
        }
    }
    var title: AppText { AppText(verbatim: size.description) }
}

enum TestSignal: String, CaseIterable, Identifiable, Sendable {
    case game30over60, game30Independent, native30, native60, fractional, fractionalIndependent, fractionalHitches
    case dynamic30to60, sceneCuts
    var id: Self { self }
    var title: AppText {
        switch self {
        case .game30over60: AppText("30 fps 内容 / 60 Hz 传输", "30 fps Content / 60 Hz Signal")
        case .game30Independent: AppText("30 / 60 · 独立重复缓冲", "30 / 60 · Separate Repeat Buffers")
        case .native30: AppText("原生 30 fps", "Native 30 fps")
        case .native60: AppText("原生 60 fps", "Native 60 fps")
        case .fractional: AppText("29.97 fps 内容 / 59.94 Hz", "29.97 fps Content / 59.94 Hz Signal")
        case .fractionalIndependent: AppText("29.97 / 59.94 · 独立重复缓冲", "29.97 / 59.94 · Separate Repeat Buffers")
        case .fractionalHitches: AppText("29.97 / 59.94 · 偶发掉帧", "29.97 / 59.94 · Occasional Drops")
        case .dynamic30to60: AppText("29.97 ↔ 59.94 · 动态往返（菜单/实机）", "29.97 ↔ 59.94 · Variable Cadence")
        case .sceneCuts: AppText("30 / 60 · 定期切场", "30 / 60 · Periodic Scene Cuts")
        }
    }
    var transportDuration: CMTime {
        switch self {
        case .native30: CMTime(value: 1, timescale: 30)
        case .fractional, .fractionalIndependent, .fractionalHitches, .dynamic30to60:
            CMTime(value: 1001, timescale: 60000)
        default: CMTime(value: 1, timescale: 60)
        }
    }
    var repeats: Int64 { self == .native30 || self == .native60 ? 1 : 2 }
    var copiesRepeatedBuffers: Bool {
        self == .game30Independent || self == .fractionalIndependent || self == .fractionalHitches
            || self == .dynamic30to60
    }

    /// The picture a transport frame carries, and the transport index where that picture first appeared.
    /// In `fractionalHitches`, every 20th picture stays up for three transport frames, like a 50 ms game hitch.
    /// In `dynamic30to60`, each 360-tick cycle alternates 3 s of 29.97 fps (2-tick) and 3 s of 59.94 fps (1-tick).
    func content(atTransport sequence: Int64) -> (picture: Int64, firstTransport: Int64) {
        switch self {
        case .fractionalHitches:
            let cycle = sequence / 41
            let offset = sequence % 41
            let local: Int64 = offset < 20 ? offset / 2 : (offset < 23 ? 10 : (offset - 1) / 2)
            return (cycle * 20 + local, cycle * 41 + (local <= 10 ? 2 * local : 2 * local + 1))
        case .dynamic30to60:
            let cycle = sequence / 360
            let offset = sequence % 360
            if offset < 180 {
                let local = offset / 2
                return (cycle * 270 + local, cycle * 360 + local * 2)
            }
            let local = 90 + (offset - 180)
            return (cycle * 270 + local, cycle * 360 + offset)
        default:
            let picture = sequence / repeats
            return (picture, picture * repeats)
        }
    }
}

enum ContentMode: String, CaseIterable, Identifiable, Sendable, Codable {
    case automatic, transport
    var id: Self { self }
    var title: AppText {
        self == .automatic ? AppText("识别重复内容", "Detect Repeated Frames") : AppText("保留全部传输帧", "Keep All Input Frames")
    }
}

enum InterpolationStrategy: Int, CaseIterable, Identifiable, Sendable, Codable {
    case off = 1
    case double = 2
    case triple = 3
    case quadruple = 4
    static func availableModes(
        developmentTools: Bool = BuildFeatures.developmentTools,
        allow120Hz: Bool = true,
        highRefreshPacing: Bool = LivePresentationController.highRefreshPacingEnabled
    ) -> [Self] {
        if developmentTools {
            return allow120Hz ? [.off, .double, .triple, .quadruple] : [.off, .double, .quadruple]
        }
        if allow120Hz {
            return highRefreshPacing ? [.off, .double, .triple, .quadruple] : [.off, .double, .triple]
        }
        return [.off, .double]
    }
    static var availableModes: [Self] { availableModes() }
    var id: Self { self }
    var title: AppText {
        switch self {
        case .off: AppText("关闭 · 原始节奏", "Off · Original Cadence")
        case .double: "2× · 30→60 / 60→120"
        case .triple: "3× · 40 → 120"
        case .quadruple: "4× · 30 → 120"
        }
    }
}

enum ProcessingBackend: String, CaseIterable, Identifiable, Sendable, Codable {
    case automatic, lowLatency, frameRateConversion, opticalFlow
    var id: Self { self }
    var title: AppText {
        switch self {
        case .automatic: AppText("按实际尺寸选择", "Automatic (by Resolution)")
        case .lowLatency: AppText("VT 低延迟视频插值", "VideoToolbox Low Latency")
        case .frameRateConversion: AppText("VT 原尺寸 FRC · 实验", "VideoToolbox Native FRC · Experimental")
        case .opticalFlow: AppText("光流原尺寸重建 · 实验", "Native Optical Flow · Experimental")
        }
    }
}

enum HybridQuality: String, CaseIterable, Identifiable, Sendable, Codable {
    case fast720, hd1080
    var id: Self { self }
    var title: AppText {
        switch self {
        case .fast720: AppText("极速低延迟（720p 引擎）", "Low Latency (720p Engine)")
        case .hd1080: AppText("高清细节（1080p 引擎）", "High Detail (1080p Engine)")
        }
    }
    var maxLowHeight: Int? {
        switch self {
        case .fast720: 720
        case .hd1080: nil
        }
    }
}

enum UpscalingStrategy: String, CaseIterable, Identifiable, Sendable, Codable {
    case off, metalFXSpatial
    var id: Self { self }
    var title: AppText { self == .off ? AppText("关闭 · 保留原尺寸", "Off · Source Resolution") : "MetalFX Spatial" }
}

enum OutputPreset: String, CaseIterable, Identifiable, Sendable, Codable {
    case double, qhd1440, uhd4K
    var id: Self { self }
    var title: AppText {
        switch self {
        case .double: AppText("宽高各 2×", "2× Width and Height")
        case .qhd1440: "2560 × 1440"
        case .uhd4K: "3840 × 2160"
        }
    }
    func size(for source: VideoSize) -> VideoSize {
        switch self {
        case .double: VideoSize(width: source.width * 2, height: source.height * 2)
        case .qhd1440: InputPreset.qhd1440.size
        case .uhd4K: InputPreset.uhd4K.size
        }
    }

    func canUpscale(from source: VideoSize) -> Bool {
        let output = size(for: source)
        let limit = InputPreset.uhd4K.size
        return output.width > source.width && output.height > source.height
            && output.width <= limit.width && output.height <= limit.height
    }
}

struct VideoSize: Sendable, Equatable, Hashable, CustomStringConvertible {
    let width: Int
    let height: Int
    var description: String { "\(width) × \(height)" }
    var pixels: Int { width * height }
}

struct PipelineError: LocalizedError, Sendable {
    let message: AppText
    init(_ message: AppText) { self.message = message }
    var errorDescription: String? { message.localized(in: .selected) }
}
