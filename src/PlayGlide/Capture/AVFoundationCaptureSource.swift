import AVFoundation
import AudioToolbox
import CoreAudio
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import Synchronization
import os

actor CaptureCatalog {
    /// Non-capture audio transports that must never be auto-matched as a capture card's companion audio.
    private static let nonExternalAudioTransports: Set<UInt32> = [
        kAudioDeviceTransportTypeBuiltIn,
        kAudioDeviceTransportTypeVirtual,
        kAudioDeviceTransportTypeAggregate,
        kAudioDeviceTransportTypeAutoAggregate,
        kAudioDeviceTransportTypeBluetooth,
        kAudioDeviceTransportTypeBluetoothLE,
        kAudioDeviceTransportTypeAirPlay,
        0x6363_7764,  // 'ccwd' Continuity Camera wireless audio
    ]

    static func isExternalCaptureAudio(transportType: Int32, uniqueID: String) -> Bool {
        guard uniqueID != "BuiltInMicrophoneDevice" else { return false }
        let transport = UInt32(bitPattern: transportType)
        return !nonExternalAudioTransports.contains(transport)
    }

    func audioDevices() -> [CaptureAudioDeviceDescriptor] {
        Self.availableAudioDevices().map {
            CaptureAudioDeviceDescriptor(
                id: $0.uniqueID, name: $0.localizedName,
                isExternal: Self.isExternalCaptureAudio(transportType: $0.transportType, uniqueID: $0.uniqueID),
                manufacturer: $0.manufacturer)
        }
    }

    func audioOutputDevices() -> [AudioOutputDeviceDescriptor] {
        Self.availableAudioOutputDevices()
    }

    static func availableAudioOutputDevices() -> [AudioOutputDeviceDescriptor] {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)
        var defaultID = AudioObjectID(kAudioObjectUnknown)
        var defaultSize = UInt32(MemoryLayout<AudioObjectID>.size)
        var defaultAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        _ = AudioObjectGetPropertyData(systemObject, &defaultAddress, 0, nil, &defaultSize, &defaultID)

        var devicesAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var byteSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(systemObject, &devicesAddress, 0, nil, &byteSize) == noErr,
            byteSize > 0
        else { return [] }
        let count = Int(byteSize) / MemoryLayout<AudioObjectID>.stride
        var ids = Array(repeating: AudioObjectID(kAudioObjectUnknown), count: count)
        let status = ids.withUnsafeMutableBytes { bytes -> OSStatus in
            guard let base = bytes.baseAddress else { return kAudioHardwareUnspecifiedError }
            return AudioObjectGetPropertyData(systemObject, &devicesAddress, 0, nil, &byteSize, base)
        }
        guard status == noErr else { return [] }

        var descriptors: [AudioOutputDeviceDescriptor] = []
        for deviceID in ids where outputChannelCount(deviceID: deviceID) > 0 {
            guard let uid = coreAudioString(objectID: deviceID, selector: kAudioDevicePropertyDeviceUID),
                !uid.isEmpty
            else { continue }
            let name = coreAudioString(objectID: deviceID, selector: kAudioObjectPropertyName) ?? uid
            descriptors.append(AudioOutputDeviceDescriptor(id: uid, name: name, isDefault: deviceID == defaultID))
        }
        return descriptors.sorted { lhs, rhs in
            if lhs.isDefault != rhs.isDefault { return lhs.isDefault }
            return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
        }
    }

    private static func outputChannelCount(deviceID: AudioObjectID) -> Int {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain)
        var byteSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &address, 0, nil, &byteSize) == noErr,
            byteSize >= UInt32(MemoryLayout<AudioBufferList>.size)
        else { return 0 }
        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(byteSize), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &byteSize, raw) == noErr else { return 0 }
        let list = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        return list.reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    private static func coreAudioString(objectID: AudioObjectID, selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = withUnsafeMutablePointer(to: &value) { pointer in
            AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, pointer)
        }
        guard status == noErr, let cfString = value?.takeRetainedValue() else { return nil }
        return cfString as String
    }

    private static func coreAudioUInt32(
        objectID: AudioObjectID, selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope
    ) -> UInt32? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        let status = AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, &value)
        return status == noErr ? value : nil
    }

    /// Resolves the physical CoreAudio output device identity and combined hardware + stream + safety + I/O buffer
    /// latency. Always call outside real-time audio locks.
    static func resolveAudioOutputIdentity(uniqueID: String?) -> AudioOutputDeviceIdentity? {
        let deviceID: AudioObjectID
        if let uniqueID, !uniqueID.isEmpty {
            var resolved = AudioObjectID(kAudioObjectUnknown)
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            var cfUID: CFString = uniqueID as CFString
            var size = UInt32(MemoryLayout<AudioObjectID>.size)
            let status = withUnsafeMutablePointer(to: &cfUID) { uidPointer in
                AudioObjectGetPropertyData(
                    AudioObjectID(kAudioObjectSystemObject), &address,
                    UInt32(MemoryLayout<CFString>.size), uidPointer, &size, &resolved)
            }
            guard status == noErr, resolved != AudioObjectID(kAudioObjectUnknown) else { return nil }
            deviceID = resolved
        } else {
            var defaultID = AudioObjectID(kAudioObjectUnknown)
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain)
            var size = UInt32(MemoryLayout<AudioObjectID>.size)
            guard
                AudioObjectGetPropertyData(
                    AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &defaultID) == noErr,
                defaultID != AudioObjectID(kAudioObjectUnknown)
            else { return nil }
            deviceID = defaultID
        }
        let resolvedUID = coreAudioString(objectID: deviceID, selector: kAudioDevicePropertyDeviceUID) ?? uniqueID ?? ""
        var sampleRateAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var sampleRate: Double = 0
        var sampleRateSize = UInt32(MemoryLayout<Double>.size)
        guard
            AudioObjectGetPropertyData(deviceID, &sampleRateAddress, 0, nil, &sampleRateSize, &sampleRate) == noErr,
            sampleRate.isFinite, sampleRate >= 8_000
        else { return nil }

        let scope = kAudioDevicePropertyScopeOutput
        let deviceLatency =
            coreAudioUInt32(objectID: deviceID, selector: kAudioDevicePropertyLatency, scope: scope) ?? 0
        let safetyOffset =
            coreAudioUInt32(objectID: deviceID, selector: kAudioDevicePropertySafetyOffset, scope: scope) ?? 0
        let bufferFrames =
            coreAudioUInt32(objectID: deviceID, selector: kAudioDevicePropertyBufferFrameSize, scope: scope) ?? 0

        var streamLatency: UInt32 = 0
        var streamsAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var streamsSize: UInt32 = 0
        if AudioObjectGetPropertyDataSize(deviceID, &streamsAddress, 0, nil, &streamsSize) == noErr,
            streamsSize >= UInt32(MemoryLayout<AudioStreamID>.size)
        {
            var streams = [AudioStreamID](repeating: 0, count: Int(streamsSize) / MemoryLayout<AudioStreamID>.size)
            if AudioObjectGetPropertyData(deviceID, &streamsAddress, 0, nil, &streamsSize, &streams) == noErr,
                let first = streams.first
            {
                streamLatency =
                    coreAudioUInt32(
                        objectID: first, selector: kAudioStreamPropertyLatency, scope: kAudioObjectPropertyScopeGlobal)
                    ?? 0
            }
        }
        let clampedLatency = Self.combinedLatencySeconds(
            device: deviceLatency, stream: streamLatency,
            safetyOffset: safetyOffset, bufferFrames: bufferFrames, sampleRate: sampleRate)
        return AudioOutputDeviceIdentity(
            deviceID: deviceID,
            uniqueID: resolvedUID,
            nominalSampleRate: sampleRate,
            bufferFrameSize: bufferFrames,
            outputLatencySeconds: clampedLatency)
    }

    /// Computes combined CoreAudio output latency in seconds using 64-bit integer summation
    /// so buggy drivers reporting `UInt32.max` for any latency component cannot trap on overflow.
    static func combinedLatencySeconds(
        device: UInt32, stream: UInt32, safetyOffset: UInt32, bufferFrames: UInt32, sampleRate: Double
    ) -> Double {
        guard sampleRate.isFinite, sampleRate >= 8_000 else { return 0 }
        let totalFrames = UInt64(device) + UInt64(stream) + UInt64(safetyOffset) + UInt64(bufferFrames)
        let totalSeconds = Double(totalFrames) / sampleRate
        return totalSeconds.isFinite ? min(0.25, max(0, totalSeconds)) : 0
    }

    /// Queries the active CoreAudio output device's combined hardware + stream + safety + I/O buffer latency.
    static func audioOutputLatencySeconds(uniqueID: String?) -> Double {
        resolveAudioOutputIdentity(uniqueID: uniqueID)?.outputLatencySeconds ?? 0
    }

    static func availableAudioDevices() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone, .external], mediaType: .audio, position: .unspecified
        ).devices
    }

    static let frameRateMatchTolerance = 0.002

    static func maximumFrameRate(allow120Hz: Bool = true) -> Double {
        allow120Hz ? 120.1 : 60.01
    }

    static func supports(
        duration: CMTime, in ranges: [(minFPS: Double, maxFPS: Double, minDuration: CMTime, maxDuration: CMTime)],
        allow120Hz: Bool = true
    ) -> Bool {
        guard duration.isNumeric, duration.seconds > 0 else { return false }
        let fps = 1 / duration.seconds
        guard fps.isFinite, fps > 0, fps <= maximumFrameRate(allow120Hz: allow120Hz) else { return false }
        return ranges.contains { range in
            (range.minDuration.isNumeric && range.maxDuration.isNumeric
                && CMTimeCompare(duration, range.minDuration) >= 0 && CMTimeCompare(duration, range.maxDuration) <= 0)
                || (fps >= range.minFPS - frameRateMatchTolerance && fps <= range.maxFPS + frameRateMatchTolerance)
        }
    }

    func devices(allow120Hz: Bool = true) -> [CaptureDeviceDescriptor] {
        let usbSnapshots = CaptureLinkDiagnostics.isEnabled ? CaptureLinkDiagnostics.snapshotUSBHostDevices() : []
        return AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified)
            .devices.map { device in
                var choices: [CaptureFormatDescriptor] = []
                for (index, format) in device.formats.enumerated() {
                    let dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                    guard dimensions.width > 0, dimensions.height > 0,
                        dimensions.width <= 3840, dimensions.height <= 2160
                    else { continue }
                    let size = VideoSize(width: Int(dimensions.width), height: Int(dimensions.height))
                    let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
                    let formatAllow120Hz = allow120Hz && !CaptureFormatDescriptor.isCompressed(subtype: subtype)
                    let maxFPS = Self.maximumFrameRate(allow120Hz: formatAllow120Hz)
                    let ranges = format.videoSupportedFrameRateRanges.map {
                        (
                            minFPS: $0.minFrameRate, maxFPS: $0.maxFrameRate,
                            minDuration: $0.minFrameDuration, maxDuration: $0.maxFrameDuration
                        )
                    }
                    // Prefer the driver's exact discrete durations before standard candidates for continuous ranges.
                    var durations: [CMTime] = []
                    for range in format.videoSupportedFrameRateRanges where range.maxFrameRate <= maxFPS {
                        durations.append(range.minFrameDuration)
                    }
                    durations.append(contentsOf: [
                        CMTime(value: 1, timescale: 30), CMTime(value: 1, timescale: 60),
                        CMTime(value: 1001, timescale: 30000), CMTime(value: 1001, timescale: 60000),
                    ])
                    if formatAllow120Hz {
                        durations.append(contentsOf: [
                            CMTime(value: 1, timescale: 120), CMTime(value: 1001, timescale: 120000),
                        ])
                    }
                    for duration in durations {
                        guard Self.supports(duration: duration, in: ranges, allow120Hz: formatAllow120Hz) else {
                            continue
                        }
                        let id = "\(index):\(duration.value):\(duration.timescale)"
                        if !choices.contains(where: {
                            $0.index == index && abs($0.duration.seconds - duration.seconds) < 0.000001
                        }) {
                            choices.append(
                                CaptureFormatDescriptor(
                                    id: id, index: index, size: size, subtype: subtype, duration: duration))
                        }
                    }
                }
                let usbLink =
                    CaptureLinkDiagnostics.isEnabled
                    ? CaptureLinkDiagnostics.matchUSBLink(
                        uniqueID: device.uniqueID, transportType: device.transportType, usbDevices: usbSnapshots)
                    : nil
                return CaptureDeviceDescriptor(
                    id: device.uniqueID, name: device.localizedName, formats: choices,
                    hasBuiltInAudio: device.hasMediaType(.audio), usbLink: usbLink)
            }
    }
}

actor AVFoundationCaptureSource: VideoCaptureSource {
    /// Four-slot bounded ingress absorbs a 2-to-3 frame UVC micro-burst (0.02–1.1 ms apart under 4K HDR)
    /// or a single ~16.8 ms processing overlap without overwriting newly arrived frames, while keeping
    /// backpressure strictly bounded.
    static let streamBufferCapacity = 4

    private static let lifecycleLogger = Logger(subsystem: "com.eliosxie.PlayGlide", category: "CaptureLifecycle")

    static func prefersSRGBActiveColorSpace(for colorMode: InputColorMode) -> Bool {
        colorMode == .sdrRec709
    }

    private let deviceID: String
    private let format: CaptureFormatDescriptor
    private let mailbox: FrameMailbox
    private let generation: UUID
    private let audioEnabled: Bool
    private let audioDeviceID: String
    private let colorMode: InputColorMode
    private let executorQueue = DispatchSerialQueue(label: "com.eliosxie.PlayGlide.capture.actor", qos: .userInitiated)
    nonisolated var unownedExecutor: UnownedSerialExecutor { executorQueue.asUnownedSerialExecutor() }
    /// Dedicated serial queue for blocking `AVCaptureSession` start/stop/teardown calls (`AVCaptureSession.h:586`)
    /// so the capture actor remains responsive to watchdog checks and user cancellation while UVC drivers hand-shake.
    private let sessionQueue = DispatchQueue(label: "com.eliosxie.PlayGlide.capture.session", qos: .userInitiated)
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "com.eliosxie.PlayGlide.capture.samples", qos: .userInteractive)
    private var delegate: CaptureDelegate?
    private let audioQueue = DispatchQueue(label: "com.eliosxie.PlayGlide.capture.audio", qos: .userInteractive)
    private var audioDelegate: CaptureAudioDelegate?
    private var audioMonitor: CaptureAudioMonitor?
    private var activeDevice: AVCaptureDevice?
    private var selectedDeviceFormat: AVCaptureDevice.Format?
    private var observedDeviceIDs: Set<String> = []
    private var recoveryPolicy = CaptureSessionRecoveryPolicy()
    private var recoveryTask: Task<Void, Never>?
    private var coldBlackRecoveryTask: Task<Void, Never>?
    private var watchdogTask: Task<Void, Never>?
    private var lastFrameReceivedAt: Double = 0
    private var lastWatchdogRecoveryAt: Double = -Double.infinity
    private var sessionStartingSince: Double?
    private var sessionRestartInFlight = false
    private var coldBlackRecoveryAttempted = false
    private let coldBlackRecoveryEnabled: Bool
    private var needsRecoveryPolicyReset = false
    private var stopRequested = false
    private var continuation: AsyncThrowingStream<VideoFrame, Error>.Continuation?
    private var observations: [any NSObjectProtocol] = []

    private static let startupStallWarning = AppText(
        "采集设备启动缓慢，正在等待驱动响应…",
        "Capture device startup is slow; waiting for driver response…")

    init(
        deviceID: String, format: CaptureFormatDescriptor, mailbox: FrameMailbox, generation: UUID,
        audioEnabled: Bool = false, audioDeviceID: String = "", colorMode: InputColorMode = .sdrRec709,
        coldBlackRecoveryEnabled: Bool = true
    ) {
        self.deviceID = deviceID
        self.format = format
        self.mailbox = mailbox
        self.generation = generation
        self.audioEnabled = audioEnabled
        self.audioDeviceID = audioDeviceID
        self.colorMode = colorMode
        self.coldBlackRecoveryEnabled = coldBlackRecoveryEnabled
    }

    func start() async throws -> AsyncThrowingStream<VideoFrame, Error> {
        guard continuation == nil, !stopRequested else {
            throw PipelineError(AppText("采集已经启动或已停止", "Capture has already started or stopped."))
        }
        let authStarted = mediaHostTime()
        let authorized: Bool
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: authorized = true
        case .notDetermined: authorized = await AVCaptureDevice.requestAccess(for: .video)
        default: authorized = false
        }
        let authSeconds = max(0, mediaHostTime() - authStarted)
        mailbox.mutate(generation) { $0.videoAuthSeconds = authSeconds }
        guard authorized else {
            throw PipelineError(
                AppText(
                    "相机权限未允许；请在系统设置 → 隐私与安全性 → 相机中允许 PlayGlide",
                    "Allow PlayGlide to use the camera in System Settings → Privacy & Security → Camera."))
        }
        try Task.checkCancellation()
        guard !stopRequested else { throw CancellationError() }
        guard
            let device = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.external], mediaType: .video,
                position: .unspecified
            ).devices.first(where: { $0.uniqueID == deviceID })
        else {
            throw PipelineError(
                AppText("所选外接视频设备已断开，请刷新设备列表", "The selected video device disconnected. Refresh the device list."))
        }
        guard !device.isInUseByAnotherApplication else {
            throw PipelineError(AppText("采集设备正被其他应用占用", "Another app is using the capture device."))
        }
        guard device.formats.indices.contains(format.index) else {
            throw PipelineError(
                AppText("设备格式已变化，请刷新并重新选择", "The device formats changed. Refresh and select a format again."))
        }
        let selected = device.formats[format.index]
        let dimensions = CMVideoFormatDescriptionGetDimensions(selected.formatDescription)
        guard Int(dimensions.width) == format.size.width, Int(dimensions.height) == format.size.height,
            CMFormatDescriptionGetMediaSubType(selected.formatDescription) == format.subtype
        else {
            throw PipelineError(
                AppText("所选格式与设备当前能力不一致，请刷新格式", "The selected format is unavailable. Refresh the format list."))
        }
        let ranges = selected.videoSupportedFrameRateRanges.map {
            (
                minFPS: $0.minFrameRate, maxFPS: $0.maxFrameRate,
                minDuration: $0.minFrameDuration, maxDuration: $0.maxFrameDuration
            )
        }
        let formatAllow120Hz = !format.isCompressed
        guard CaptureCatalog.supports(duration: format.duration, in: ranges, allow120Hz: formatAllow120Hz)
        else { throw PipelineError(AppText("设备不支持所选帧时长", "The device does not support the selected frame duration.")) }
        var selectedAudioDevice: AVCaptureDevice?
        if audioEnabled {
            let audioDevice: AVCaptureDevice
            if audioDeviceID.isEmpty || audioDeviceID == deviceID {
                guard device.hasMediaType(.audio) else {
                    throw PipelineError(
                        AppText(
                            "所选视频设备没有音频端口；请在音频输入中选择采集卡对应的 HDMI 音频设备",
                            "The selected video device has no audio port. Choose the capture card's HDMI audio device under Audio Input."
                        ))
                }
                audioDevice = device
            } else {
                guard
                    let selectedAudio = CaptureCatalog.availableAudioDevices().first(where: {
                        $0.uniqueID == audioDeviceID
                    })
                else {
                    throw PipelineError(
                        AppText(
                            "所选音频设备已断开，请刷新并重新选择采集卡音频输入",
                            "The audio device disconnected. Refresh and select the capture audio input again."))
                }
                audioDevice = selectedAudio
            }
            guard !audioDevice.isInUseByAnotherApplication else {
                throw PipelineError(AppText("采集卡音频设备正被其他应用占用", "Another app is using the capture-card audio device."))
            }
            let audioAuthorized: Bool
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .authorized: audioAuthorized = true
            case .notDetermined: audioAuthorized = await AVCaptureDevice.requestAccess(for: .audio)
            default: audioAuthorized = false
            }
            guard audioAuthorized else {
                throw PipelineError(
                    AppText(
                        "音频权限未允许；请在系统设置 → 隐私与安全性 → 麦克风中允许 PlayGlide，或关闭采集卡音频",
                        "Allow PlayGlide to use the microphone in System Settings → Privacy & Security → Microphone, or turn off capture audio."
                    ))
            }
            try Task.checkCancellation()
            guard !stopRequested else { throw CancellationError() }
            selectedAudioDevice = audioDevice
        }
        guard !stopRequested else { throw CancellationError() }
        // Construct inputs only after all requested permissions have been granted.
        let input = try AVCaptureDeviceInput(device: device)
        let audioInput: AVCaptureDeviceInput?
        if let selectedAudioDevice {
            if selectedAudioDevice.uniqueID == deviceID {
                audioInput = input
            } else {
                audioInput = try AVCaptureDeviceInput(device: selectedAudioDevice)
            }
        } else {
            audioInput = nil
        }
        let output = AVCaptureVideoDataOutput()
        let pair = AsyncThrowingStream<VideoFrame, Error>.makeStream(
            bufferingPolicy: .bufferingNewest(Self.streamBufferCapacity))
        continuation = pair.continuation
        let sink = CaptureDelegate(
            continuation: pair.continuation, format: format, mailbox: mailbox, generation: generation,
            colorMode: colorMode, synchronizationClock: session.synchronizationClock,
            coldBlackRecoveryEnabled: coldBlackRecoveryEnabled,
            onHealthyFrame: { [weak self] signal in
                Task { await self?.noteHealthyFrame(signal) }
            },
            onColdBlackRecovery: { [weak self] summary in
                Task { await self?.scheduleColdBlackRecovery(summary) }
            })
        delegate = sink
        var deferredAudioMonitor: CaptureAudioMonitor?
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            session.beginConfiguration()
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                throw PipelineError(AppText("无法连接视频输入", "Could not connect the video input."))
            }
            session.addInput(input)
            device.activeFormat = selected
            device.activeVideoMinFrameDuration = format.duration
            device.activeVideoMaxFrameDuration = format.duration
            if Self.prefersSRGBActiveColorSpace(for: colorMode), selected.supportedColorSpaces.contains(.sRGB) {
                device.activeColorSpace = .sRGB
            }
            // UVC capture cards (e.g. Elgato 4K X under 4K HDR) deliver 2-to-3 frame micro-bursts 0.02–1.1 ms
            // apart while copyPlanes runs for ~0.55 ms; letting AVCaptureVideoDataOutput discard "late" callbacks
            // drops 10% of valid frames. Bounded queuing is enforced by AsyncThrowingStream(.bufferingNewest(4)).
            output.alwaysDiscardsLateVideoFrames = false
            guard session.canAddOutput(output) else {
                session.commitConfiguration()
                throw PipelineError(AppText("无法创建逐帧视频输出", "Could not create the frame-by-frame video output."))
            }
            session.addOutput(output)
            let preferred = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            let pixelFormat: OSType
            if output.availableVideoPixelFormatTypes.contains(preferred) {
                pixelFormat = preferred
            } else if output.availableVideoPixelFormatTypes.contains(kCVPixelFormatType_32BGRA) {
                pixelFormat = kCVPixelFormatType_32BGRA
            } else {
                session.commitConfiguration()
                throw PipelineError(
                    AppText("设备无法输出支持的 YUV/BGRA 像素格式", "The device could not output a supported YUV or BGRA format."))
            }
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: pixelFormat]
            output.setSampleBufferDelegate(sink, queue: queue)
            observedDeviceIDs = [deviceID]
            if let audioInput {
                if audioInput !== input {
                    guard session.canAddInput(audioInput) else {
                        session.commitConfiguration()
                        throw PipelineError(
                            AppText(
                                "无法将所选音频输入加入同一采集会话",
                                "Could not add the selected audio input to the video capture session."
                            )
                        )
                    }
                    session.addInput(audioInput)
                }
                let audioOutput = AVCaptureAudioDataOutput()
                audioOutput.audioSettings = [
                    AVFormatIDKey: kAudioFormatLinearPCM,
                    AVLinearPCMBitDepthKey: 32,
                    AVLinearPCMIsFloatKey: true,
                    AVLinearPCMIsNonInterleaved: false,
                ]
                guard session.canAddOutput(audioOutput) else {
                    session.commitConfiguration()
                    throw PipelineError(AppText("无法创建采集卡音频输出", "Could not create capture-card audio output."))
                }
                // Explicit ports prevent a multiplexed video device from stealing a separately selected audio input.
                session.addOutputWithNoConnections(audioOutput)
                let ports = audioInput.ports.filter { $0.mediaType == .audio }
                guard !ports.isEmpty else {
                    session.commitConfiguration()
                    throw PipelineError(
                        AppText(
                            "所选音频输入没有可用音频端口",
                            "The selected audio input has no available audio port."))
                }
                let connection = AVCaptureConnection(inputPorts: ports, output: audioOutput)
                guard session.canAddConnection(connection) else {
                    session.commitConfiguration()
                    throw PipelineError(
                        AppText(
                            "驱动无法在当前视频格式下同时提供音频",
                            "The driver could not provide audio with the selected video format."))
                }
                session.addConnection(connection)
                let monitor = CaptureAudioMonitor(
                    mailbox: mailbox, generation: generation,
                    installSystemObserver: true,
                    failure: { pair.continuation.finish(throwing: PipelineError($0)) })
                let audioSink = CaptureAudioDelegate(monitor: monitor)
                audioMonitor = monitor
                audioDelegate = audioSink
                audioOutput.setSampleBufferDelegate(audioSink, queue: audioQueue)
                if PipelineSession.preconfigureOnStartEnabled {
                    deferredAudioMonitor = monitor
                } else {
                    monitor.start(on: audioQueue)
                }
                observedDeviceIDs.insert(audioInput.device.uniqueID)
            }
            session.commitConfiguration()
        }
        if let deferredAudioMonitor {
            let targetQueue = audioQueue
            targetQueue.async {
                deferredAudioMonitor.start(on: targetQueue)
            }
        }
        sink.setSynchronizationClock(session.synchronizationClock)
        activeDevice = device
        selectedDeviceFormat = selected
        lastFrameReceivedAt = mediaHostTime()
        installObservations()
        startNoFrameWatchdog()
        try Task.checkCancellation()
        guard !stopRequested else { throw CancellationError() }
        // Run blocking startRunning on dedicated sessionQueue while holding device.lockForConfiguration()
        // on that same queue (AVCaptureSession.h:586), keeping the capture actor free for watchdog & stop().
        let startBegin = mediaHostTime()
        sessionStartingSince = startBegin
        let startResult = try await startSessionOffActor(device: device, selected: selected)
        sessionStartingSince = nil
        let startSeconds = max(0, mediaHostTime() - startBegin)
        mailbox.mutate(generation) {
            $0.captureSessionStartSeconds = startSeconds
            if $0.signalWarning == Self.startupStallWarning {
                $0.signalWarning = nil
            }
        }
        if stopRequested || Task.isCancelled {
            if startResult.isRunning {
                await stopSessionOffActor(removeIO: false)
            }
            throw CancellationError()
        }
        sink.setSynchronizationClock(startResult.syncClock)
        guard startResult.isRunning else {
            throw PipelineError(
                AppText(
                    "设备无法启动，可能被占用或驱动不可用",
                    "The device could not start. It may be in use, or its driver may be unavailable."))
        }
        let actual = startResult.actualDimensions
        guard actual.width == dimensions.width, actual.height == dimensions.height,
            abs(startResult.actualMinDuration.seconds - format.duration.seconds) < 0.00001
        else {
            await stopSessionOffActor(removeIO: false)
            throw PipelineError(
                AppText(
                    "驱动替换了所选输入格式，已停止采集；请重新选择真实可用格式",
                    "The driver substituted the selected format. Select an available format and start capture again."))
        }
        return pair.stream
    }

    private struct SessionStartResult: Sendable {
        let isRunning: Bool
        let syncClock: CMClock?
        let actualDimensions: CMVideoDimensions
        let actualMinDuration: CMTime
    }

    private func startSessionOffActor(
        device: AVCaptureDevice, selected: AVCaptureDevice.Format
    ) async throws -> SessionStartResult {
        let duration = format.duration
        let prefersSRGB = Self.prefersSRGBActiveColorSpace(for: colorMode)
        let sessionBox = CaptureSessionQueueBox(value: session)
        let deviceBox = CaptureSessionQueueBox(value: device)
        let formatBox = CaptureSessionQueueBox(value: selected)
        return try await withCheckedThrowingContinuation { continuation in
            sessionQueue.async {
                let session = sessionBox.value
                let device = deviceBox.value
                let selected = formatBox.value
                do {
                    try device.lockForConfiguration()
                    defer { device.unlockForConfiguration() }
                    device.activeFormat = selected
                    device.activeVideoMinFrameDuration = duration
                    device.activeVideoMaxFrameDuration = duration
                    if prefersSRGB, selected.supportedColorSpaces.contains(.sRGB) {
                        device.activeColorSpace = .sRGB
                    }
                    // Keep the configuration lock through startRunning on macOS; never execute this on MainActor.
                    session.startRunning()
                    let actual = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
                    let minDuration = device.activeVideoMinFrameDuration
                    let result = SessionStartResult(
                        isRunning: session.isRunning,
                        syncClock: session.synchronizationClock,
                        actualDimensions: actual,
                        actualMinDuration: minDuration)
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func stopSessionOffActor(removeIO: Bool) async {
        let sessionBox = CaptureSessionQueueBox(value: session)
        await withCheckedContinuation { continuation in
            sessionQueue.async {
                let session = sessionBox.value
                if session.isRunning { session.stopRunning() }
                if removeIO {
                    session.beginConfiguration()
                    for input in session.inputs { session.removeInput(input) }
                    for output in session.outputs { session.removeOutput(output) }
                    session.commitConfiguration()
                }
                continuation.resume()
            }
        }
    }

    private func installObservations() {
        let ids = observedDeviceIDs
        observations.append(
            NotificationCenter.default.addObserver(
                forName: AVCaptureDevice.wasDisconnectedNotification,
                object: nil, queue: nil
            ) { [weak self] notification in
                guard let id = (notification.object as? AVCaptureDevice)?.uniqueID, ids.contains(id) else { return }
                Task {
                    await self?.fail(
                        AppText("采集卡已断开，请重新连接后刷新设备", "The capture card disconnected. Reconnect it and refresh devices.")
                    )
                }
            })
        observations.append(
            NotificationCenter.default.addObserver(
                forName: AVCaptureSession.runtimeErrorNotification,
                object: session, queue: nil
            ) { [weak self] notification in
                let detail =
                    (notification.userInfo?[AVCaptureSessionErrorKey] as? Error).map { AppText(error: $0) }
                    ?? AppText("未知采集错误", "Unknown capture error")
                Task { await self?.handleRuntimeError(detail) }
            })
    }

    private func handleRuntimeError(_ detail: AppText) {
        guard !stopRequested, continuation != nil else { return }
        guard recoveryTask == nil else { return }
        let connected = activeDevice?.isConnected ?? false
        guard let delayMs = recoveryPolicy.nextDelayMilliseconds(at: mediaHostTime(), deviceConnected: connected) else {
            fail(AppText("采集会话错误：\(detail.chinese)", "Capture session error: \(detail.english)"))
            return
        }
        mailbox.flush(generation)
        mailbox.mutate(generation) {
            $0.signalWarning = AppText("HDMI 信号异常，正在自动恢复…", "HDMI signal interrupted. Trying to recover…")
        }
        recoveryTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(delayMs))
            await self?.attemptSessionRecovery(detail)
        }
    }

    private func noteHealthyFrame(_ signal: CaptureHealthSignal) {
        switch signal {
        case .accepted(let arrival):
            lastFrameReceivedAt = arrival
            if needsRecoveryPolicyReset {
                needsRecoveryPolicyReset = false
                recoveryPolicy.reset()
            }
        case .policyFiltered(let arrival):
            // Valid advancing HDR frames filtered only by SDR policy keep the no-frame watchdog
            // alive without prematurely resetting runtime-error recovery backoff.
            lastFrameReceivedAt = arrival
        }
    }

    static func shouldTriggerWatchdog(
        now: Double, lastFrameReceivedAt: Double, lastWatchdogRecoveryAt: Double
    ) -> Bool {
        now.isFinite && lastFrameReceivedAt.isFinite
            && now - lastFrameReceivedAt > 4.0 && now - lastWatchdogRecoveryAt >= 10.0
    }

    private func startNoFrameWatchdog() {
        watchdogTask?.cancel()
        watchdogTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                guard !Task.isCancelled, let self else { break }
                await self.checkNoFrameWatchdog()
            }
        }
    }

    private func checkNoFrameWatchdog() async {
        guard !stopRequested, continuation != nil, recoveryTask == nil else { return }
        let now = mediaHostTime()
        if let startingSince = sessionStartingSince {
            if now - startingSince > 4.0 {
                mailbox.mutate(generation) {
                    $0.startupSessionStalled = true
                    if $0.signalWarning == nil {
                        $0.signalWarning = Self.startupStallWarning
                    }
                }
            }
            return
        }
        guard !sessionRestartInFlight, activeDevice?.isConnected == true else { return }
        // Trigger at most one gentle format-preserving re-handshake every 10 s if stalled > 4 s.
        guard
            Self.shouldTriggerWatchdog(
                now: now, lastFrameReceivedAt: lastFrameReceivedAt, lastWatchdogRecoveryAt: lastWatchdogRecoveryAt)
        else { return }
        lastWatchdogRecoveryAt = now
        _ = await reapplyFormatAndRestartSession()
    }

    @discardableResult
    private func reapplyFormatAndRestartSession() async -> Bool {
        guard !sessionRestartInFlight, let device = activeDevice, device.isConnected else { return false }
        sessionRestartInFlight = true
        defer { sessionRestartInFlight = false }
        // Clear any stale pre-restart clock domain before restarting the capture graph (AVCaptureSession.h:617).
        delegate?.setSynchronizationClock(nil)
        let duration = format.duration
        let prefersSRGB = Self.prefersSRGBActiveColorSpace(for: colorMode)
        let sessionBox = CaptureSessionQueueBox(value: session)
        let deviceBox = CaptureSessionQueueBox(value: device)
        let formatBox = selectedDeviceFormat.map { CaptureSessionQueueBox(value: $0) }
        let restarted: (isRunning: Bool, syncClock: CMClock?) = await withCheckedContinuation { continuation in
            sessionQueue.async {
                let session = sessionBox.value
                let device = deviceBox.value
                if session.isRunning {
                    session.stopRunning()
                }
                if let selected = formatBox?.value {
                    do {
                        try device.lockForConfiguration()
                        defer { device.unlockForConfiguration() }
                        device.activeFormat = selected
                        device.activeVideoMinFrameDuration = duration
                        device.activeVideoMaxFrameDuration = duration
                        if prefersSRGB, selected.supportedColorSpaces.contains(.sRGB) {
                            device.activeColorSpace = .sRGB
                        }
                        // Keep device configuration lock through startRunning on macOS so sessionPreset does not
                        // reset activeFormat/frame duration (AVCaptureDevice.h:369-380 applies auto inputPriority on iOS).
                        session.startRunning()
                        continuation.resume(returning: (session.isRunning, session.synchronizationClock))
                        return
                    } catch {
                        // Fall back to restarting without configuration lock if driver transiently rejects locking.
                    }
                }
                session.startRunning()
                continuation.resume(returning: (session.isRunning, session.synchronizationClock))
            }
        }
        guard !stopRequested else {
            if restarted.isRunning {
                await stopSessionOffActor(removeIO: false)
            }
            return false
        }
        delegate?.setSynchronizationClock(restarted.syncClock)
        return restarted.isRunning
    }

    private func attemptSessionRecovery(_ detail: AppText) async {
        recoveryTask = nil
        guard !stopRequested, continuation != nil else { return }
        guard activeDevice?.isConnected == true else {
            fail(AppText("采集卡已断开，请重新连接后刷新设备", "The capture card disconnected. Reconnect it and refresh devices."))
            return
        }
        // runtimeErrorNotification can fire while session.isRunning still reports true;
        // stop first so CMIOGraph tears down the stalled stream before restarting with locked format.
        let running = await reapplyFormatAndRestartSession()
        guard !stopRequested, continuation != nil else { return }
        if running {
            needsRecoveryPolicyReset = true
            lastFrameReceivedAt = mediaHostTime()
            mailbox.mutate(generation) { $0.captureRecoveries += 1 }
        } else {
            handleRuntimeError(detail)
        }
    }

    private func scheduleColdBlackRecovery(_ summary: ColdStartBlackFramePolicy.TriggerSummary) {
        guard coldBlackRecoveryEnabled, !stopRequested, continuation != nil,
            recoveryTask == nil, coldBlackRecoveryTask == nil, !sessionRestartInFlight, !coldBlackRecoveryAttempted,
            activeDevice?.isConnected == true, selectedDeviceFormat != nil
        else { return }
        coldBlackRecoveryAttempted = true
        coldBlackRecoveryTask = Task { [weak self] in
            await self?.performColdBlackRecovery(summary)
        }
    }

    private func performColdBlackRecovery(_ summary: ColdStartBlackFramePolicy.TriggerSummary) async {
        defer { coldBlackRecoveryTask = nil }
        guard !stopRequested, !Task.isCancelled, continuation != nil,
            recoveryTask == nil, !sessionRestartInFlight,
            let device = activeDevice, device.isConnected, let selected = selectedDeviceFormat
        else { return }
        sessionRestartInFlight = true
        defer { sessionRestartInFlight = false }
        let range = summary.pixelRange
        let elapsedMs = Int((summary.elapsedSeconds * 1000).rounded())
        Self.lifecycleLogger.notice(
            "coldBlackRecovery start blackFrames=\(summary.blackFrameCount, privacy: .public) elapsedMs=\(elapsedMs, privacy: .public) c0=[\(range.minX, privacy: .public)..\(range.maxX, privacy: .public)] c1=[\(range.minY, privacy: .public)..\(range.maxY, privacy: .public)] c2=[\(range.minZ, privacy: .public)..\(range.maxZ, privacy: .public)]"
        )
        delegate?.setSynchronizationClock(nil)
        mailbox.flush(generation)
        await stopSessionOffActor(removeIO: false)
        try? await Task.sleep(for: .milliseconds(150))
        guard !stopRequested, !Task.isCancelled, continuation != nil, device.isConnected else { return }
        do {
            let restarted = try await startSessionOffActor(device: device, selected: selected)
            if stopRequested || Task.isCancelled {
                if restarted.isRunning {
                    await stopSessionOffActor(removeIO: false)
                }
                return
            }
            guard restarted.isRunning else {
                Self.lifecycleLogger.error("coldBlackRecovery restarted session not running")
                handleRuntimeError(AppText("冷启动黑屏自动重握手失败", "Cold-start black-frame recovery failed."))
                return
            }
            delegate?.setSynchronizationClock(restarted.syncClock)
            delegate?.noteColdBlackRecoveryCompleted()
            lastFrameReceivedAt = mediaHostTime()
            mailbox.mutate(generation) {
                $0.captureRecoveries += 1
                $0.coldBlackRecoveries += 1
            }
            Self.lifecycleLogger.notice("coldBlackRecovery completed running=true")
        } catch {
            guard !stopRequested, !Task.isCancelled else { return }
            let message = error.localizedDescription
            Self.lifecycleLogger.error("coldBlackRecovery failed error=\(message, privacy: .public)")
            handleRuntimeError(AppText(error: error))
        }
    }

    private func fail(_ message: AppText) {
        watchdogTask?.cancel()
        watchdogTask = nil
        recoveryTask?.cancel()
        recoveryTask = nil
        coldBlackRecoveryTask?.cancel()
        coldBlackRecoveryTask = nil
        continuation?.finish(throwing: PipelineError(message))
    }

    func stop() async {
        stopRequested = true
        sessionStartingSince = nil
        watchdogTask?.cancel()
        watchdogTask = nil
        recoveryTask?.cancel()
        recoveryTask = nil
        coldBlackRecoveryTask?.cancel()
        coldBlackRecoveryTask = nil
        audioMonitor?.stop()
        continuation?.finish()
        continuation = nil
        for observer in observations { NotificationCenter.default.removeObserver(observer) }
        observations.removeAll()
        for output in session.outputs {
            (output as? AVCaptureVideoDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
            (output as? AVCaptureAudioDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
        }
        await stopSessionOffActor(removeIO: true)
        // Drain the serial callback queue before releasing its actor-owned delegate/converter.
        await withCheckedContinuation { continuation in queue.async { continuation.resume() } }
        await withCheckedContinuation { continuation in audioQueue.async { continuation.resume() } }
        activeDevice = nil
        selectedDeviceFormat = nil
        delegate = nil
        audioDelegate = nil
        audioMonitor = nil
    }
}

private struct CaptureSessionQueueBox<Value>: @unchecked Sendable {
    let value: Value
}

enum CaptureHealthSignal: Sendable, Equatable {
    case accepted(Double)
    case policyFiltered(Double)
}

/// AVFoundation invokes these methods on exactly one configured serial queue.
final class CaptureDelegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private static let lifecycleLogger = Logger(subsystem: "com.eliosxie.PlayGlide", category: "CaptureLifecycle")

    let continuation: AsyncThrowingStream<VideoFrame, Error>.Continuation
    let format: CaptureFormatDescriptor
    let mailbox: FrameMailbox
    let generation: UUID
    let colorMode: InputColorMode
    private let synchronizationClock = Mutex<CMClock?>(nil)
    private let awaitingPostRecoveryFirstFrame = Mutex(false)
    private let coldBlackRecoveryEnabled: Bool
    private let onHealthyFrame: (@Sendable (CaptureHealthSignal) -> Void)?
    private let onColdBlackRecovery: (@Sendable (ColdStartBlackFramePolicy.TriggerSummary) -> Void)?
    private let ingest: CaptureFrameIngest
    private var gate = CaptureSampleGate()
    private var coldBlackPolicy = ColdStartBlackFramePolicy()
    private var loggedInitialFrameRange = false
    private var sequence: Int64 = 0
    private var activeWarning: AppText?
    private var lastHealthyNotificationAt: Double = -Double.infinity
    private var lastPolicyFilteredPTS: CMTime?

    init(
        continuation: AsyncThrowingStream<VideoFrame, Error>.Continuation, format: CaptureFormatDescriptor,
        mailbox: FrameMailbox, generation: UUID, colorMode: InputColorMode = .sdrRec709,
        synchronizationClock: CMClock? = nil,
        coldBlackRecoveryEnabled: Bool = true,
        onHealthyFrame: (@Sendable (CaptureHealthSignal) -> Void)? = nil,
        onColdBlackRecovery: (@Sendable (ColdStartBlackFramePolicy.TriggerSummary) -> Void)? = nil
    ) {
        self.continuation = continuation
        self.format = format
        self.mailbox = mailbox
        self.generation = generation
        self.colorMode = colorMode
        self.synchronizationClock.withLock { $0 = synchronizationClock }
        self.coldBlackRecoveryEnabled = coldBlackRecoveryEnabled
        self.onHealthyFrame = onHealthyFrame
        self.onColdBlackRecovery = onColdBlackRecovery
        self.ingest = CaptureFrameIngest(colorMode: colorMode)
    }

    var currentSynchronizationClock: CMClock? {
        synchronizationClock.withLock { $0 }
    }

    func setSynchronizationClock(_ clock: CMClock?) {
        synchronizationClock.withLock { $0 = clock }
    }

    func noteColdBlackRecoveryCompleted() {
        awaitingPostRecoveryFirstFrame.withLock { $0 = true }
    }

    static func classifyDropReason(attachment: String?) -> CaptureDropReason {
        guard let attachment else { return .unknown }
        if attachment == (kCMSampleBufferDroppedFrameReason_FrameWasLate as String) {
            return .frameWasLate
        }
        if attachment == (kCMSampleBufferDroppedFrameReason_OutOfBuffers as String) {
            return .outOfBuffers
        }
        if attachment == (kCMSampleBufferDroppedFrameReason_Discontinuity as String) {
            return .discontinuity
        }
        return .unknown
    }

    static func classifyDropReason(from sampleBuffer: CMSampleBuffer) -> CaptureDropReason {
        let attachment =
            CMGetAttachment(
                sampleBuffer, key: kCMSampleBufferAttachmentKey_DroppedFrameReason, attachmentModeOut: nil)
            as? String
        return classifyDropReason(attachment: attachment)
    }

    static func sampleAgeSeconds(sampleTime: CMTime, arrival: Double, clock: CMClock?) -> Double? {
        guard let clock, sampleTime.isNumeric else { return nil }
        let hostTime = CMSyncConvertTime(sampleTime, from: clock, to: CMClockGetHostTimeClock())
        guard hostTime.isNumeric else { return nil }
        let age = arrival - hostTime.seconds
        guard age.isFinite, age >= 0, age <= 5.0 else { return nil }
        return age
    }
    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        processSampleBuffer(sampleBuffer, arrival: mediaHostTime())
    }

    func processSampleBuffer(_ sampleBuffer: CMSampleBuffer, arrival: Double = mediaHostTime()) {
        autoreleasepool {
            do {
                let buffer = CMSampleBufferGetImageBuffer(sampleBuffer)
                let size = buffer.map {
                    VideoSize(width: CVPixelBufferGetWidth($0), height: CVPixelBufferGetHeight($0))
                }
                let transfer = buffer.flatMap {
                    CVBufferCopyAttachment($0, kCVImageBufferTransferFunctionKey, nil) as? String
                }
                let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
                let pixelFormat = buffer.map { CVPixelBufferGetPixelFormatType($0) }
                let reliableHDRMeta =
                    pixelFormat.map {
                        CaptureSampleGate.carriesReliableHDRTransferMetadata(pixelFormat: $0)
                    } ?? false
                let decision = gate.evaluate(
                    hasImage: buffer != nil, size: size, transferFunction: transfer, timestampValid: time.isNumeric,
                    allowsHDR: colorMode != .sdrRec709, requiresHDR: colorMode == .hdr10PQ,
                    reliableHDRTransferMetadata: reliableHDRMeta)
                switch decision {
                case .dropTransient(let hdr, let warning):
                    sequence += 1
                    let warningChanged = warning != nil && activeWarning != warning
                    if let warning { activeWarning = warning }
                    let gateReason: CaptureGateDropReason
                    if buffer == nil {
                        gateReason = .noImage
                    } else if !time.isNumeric {
                        gateReason = .invalidTimestamp
                    } else if hdr {
                        gateReason = .hdrPolicy
                    } else {
                        gateReason = .invalidSize
                    }
                    mailbox.mutate(generation) {
                        $0.rawVideoCallbacks += 1
                        if $0.firstRawVideoCallbackAt == nil { $0.firstRawVideoCallbackAt = arrival }
                        $0.ingressDropped += 1
                        $0.gateDropReasons[gateReason, default: 0] += 1
                        if hdr { $0.hdrFramesSkipped += 1 }
                        if warningChanged { $0.signalWarning = warning }
                    }
                    // Only a valid, timestamp-advancing stream filtered explicitly by the user's SDR color policy
                    // keeps the no-frame watchdog alive; corrupt/empty/frozen samples must still trigger recovery.
                    let validPolicyFilteredStream =
                        hdr && buffer != nil && time.isNumeric
                        && (lastPolicyFilteredPTS.map { CMTimeCompare(time, $0) > 0 } ?? true)
                    if validPolicyFilteredStream {
                        lastPolicyFilteredPTS = time
                        if let onHealthyFrame, arrival - lastHealthyNotificationAt >= 0.5 {
                            lastHealthyNotificationAt = arrival
                            onHealthyFrame(.policyFiltered(arrival))
                        }
                    }
                    return
                case .accept(let rehandshaked, let warning):
                    guard let buffer else { return }
                    lastPolicyFilteredPTS = nil
                    let rawDuration = CMSampleBufferGetDuration(sampleBuffer)
                    let duration = rawDuration.isNumeric && rawDuration.seconds > 0 ? rawDuration : format.duration
                    // Establish an owned immutable boundary; capture-pool aliases never cross executors.
                    // A matching SDR Rec.709 surface is copied plane by plane instead of a GPU round trip.
                    let owned = try ingest.ingest(buffer)
                    let needsPostRecoveryLog = awaitingPostRecoveryFirstFrame.withLock { pending -> Bool in
                        guard pending else { return false }
                        pending = false
                        return true
                    }
                    let needsStartupObservation = !loggedInitialFrameRange || coldBlackPolicy.state == .observing
                    let resolvedSignature: PictureSignature?
                    if needsStartupObservation || needsPostRecoveryLog {
                        let sig =
                            owned.signature ?? owned.pixelBuffer.withUnsafeBuffer { ContentDetector.sampleRaw($0) }
                        resolvedSignature = sig
                        if !loggedInitialFrameRange || needsPostRecoveryLog {
                            let tag = needsPostRecoveryLog ? "postRecoveryFirstFrame" : "firstFrame"
                            loggedInitialFrameRange = true
                            let fmt = fourCC(owned.pixelBuffer.withUnsafeBuffer { CVPixelBufferGetPixelFormatType($0) })
                            let frameSize = owned.pixelBuffer.size
                            if let sig, let range = sig.pixelRangeSummary() {
                                Self.lifecycleLogger.info(
                                    "\(tag, privacy: .public) fmt=\(fmt, privacy: .public) size=\(frameSize.width, privacy: .public)x\(frameSize.height, privacy: .public) hdr10=\(owned.isHDR10PQ, privacy: .public) c0=[\(range.minX, privacy: .public)..\(range.maxX, privacy: .public)] c1=[\(range.minY, privacy: .public)..\(range.maxY, privacy: .public)] c2=[\(range.minZ, privacy: .public)..\(range.maxZ, privacy: .public)] uniformBlack=\(sig.isUniformBlack, privacy: .public)"
                                )
                            } else {
                                Self.lifecycleLogger.info(
                                    "\(tag, privacy: .public) fmt=\(fmt, privacy: .public) size=\(frameSize.width, privacy: .public)x\(frameSize.height, privacy: .public) hdr10=\(owned.isHDR10PQ, privacy: .public) signature=nil"
                                )
                            }
                        }
                        if coldBlackPolicy.state == .observing,
                            case .triggerRecovery(let summary) = coldBlackPolicy.observe(
                                at: arrival, signature: sig, enabled: coldBlackRecoveryEnabled)
                        {
                            onColdBlackRecovery?(summary)
                        }
                    } else {
                        resolvedSignature = owned.signature
                    }
                    let frame = VideoFrame(
                        pixelBuffer: owned.pixelBuffer, presentationTime: time, duration: duration,
                        sequence: sequence, arrivalTime: arrival, pictureSignature: resolvedSignature)
                    sequence += 1
                    let warningChanged = activeWarning != warning
                    activeWarning = warning
                    let sampleAge = Self.sampleAgeSeconds(
                        sampleTime: time, arrival: arrival, clock: synchronizationClock.withLock { $0 })
                    mailbox.recordCaptureIngest(
                        copied: owned.copied, seconds: mediaHostTime() - arrival,
                        surface: owned.changedDescription?.summary, rehandshaked: rehandshaked,
                        detectedHDR10: owned.isHDR10PQ, sampleAgeSeconds: sampleAge,
                        signalWarning: warning, updateWarning: warningChanged, rawCallbackAt: arrival,
                        generation: generation)
                    mailbox.capture(frame, generation: generation)
                    if let onHealthyFrame, arrival - lastHealthyNotificationAt >= 0.5 {
                        lastHealthyNotificationAt = arrival
                        onHealthyFrame(.accepted(arrival))
                    }
                    switch continuation.yield(frame) {
                    case .dropped(let dropped): mailbox.recordInputOverwrite(dropped, generation: generation)
                    case .terminated: break
                    case .enqueued: break
                    @unknown default: break
                    }
                }
            } catch let error as CVError where error == .wouldExceedAllocationThreshold {
                sequence += 1
                mailbox.mutate(generation) {
                    $0.rawVideoCallbacks += 1
                    if $0.firstRawVideoCallbackAt == nil { $0.firstRawVideoCallbackAt = arrival }
                    $0.ingressDropped += 1
                    $0.gateDropReasons[.poolLimit, default: 0] += 1
                }
            } catch { continuation.finish(throwing: error) }
        }
    }
    func captureOutput(
        _ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        sequence += 1
        let reason = Self.classifyDropReason(from: sampleBuffer)
        mailbox.mutate(generation) {
            $0.ingressDropped += 1
            $0.ingressDropReasons[reason, default: 0] += 1
        }
    }
}
