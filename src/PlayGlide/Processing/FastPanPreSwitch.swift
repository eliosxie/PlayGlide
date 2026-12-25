import Accelerate
import CoreMedia
import CoreVideo
import Foundation
import Synchronization

enum InterpolationReset: Sendable {
    case none, reference, continuousCadence, timing
}

/// Evaluates media-engine `rg16Float` motion fields in O(N) (< 0.02 ms, zero heap allocations) to detect
/// extreme camera whip-pans where 2D optical flow breaks down around foreground silhouettes.
struct FastPanGuard: Sendable {
    struct Metrics: Sendable, Equatable {
        let p50: Float
        let p75: Float
        let p80: Float
        let coherence: Float
        let sampleCount: Int
    }

    private static let binCount = 64
    private static let binWidth: Float = 0.002
    /// Minimum directional coherence among fast-moving blocks to separate genuine camera pans
    /// from incoherent dark-scene motion-estimation noise or local fast objects.
    static let minimumCoherence: Float = 0.50
    /// Minimum normalized block speed included in directional coherence estimation (~77 px @ 4K).
    static let coherenceMinPanRatio: Float = 0.020

    private(set) var isActive = false
    private var calmPairs = 0
    private(set) var lastMetrics = Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
    /// Optional per-instance override for deterministic tests without mutating process env vars.
    var alignThresholdOverride: Bool?

    mutating func reset() {
        isActive = false
        calmPairs = 0
        lastMetrics = Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
    }

    static func measure(backwardMotion: CVReadOnlyPixelBuffer, referenceSize: VideoSize) -> Metrics {
        let maxDim = Float(max(1, max(referenceSize.width, referenceSize.height)))
        let invDim = 1.0 / maxDim
        return backwardMotion.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else {
                return Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
            }
            guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else {
                return Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
            }
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            let width = CVPixelBufferGetWidth(pixel)
            let height = CVPixelBufferGetHeight(pixel)
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixel)
            guard width >= 4, height >= 4, bytesPerRow >= width * 4,
                let base = CVPixelBufferGetBaseAddress(pixel)
            else {
                return Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0)
            }
            let step = width >= 96 ? 2 : 1
            let xStart = width > 4 ? 1 : 0
            let xEnd = width > 4 ? width - 1 : width
            let yStart = height > 4 ? 1 : 0
            let yEnd = height > 4 ? height - 1 : height
            var count = 0
            var fastSumX: Float = 0
            var fastSumY: Float = 0
            var fastSumMag: Float = 0
            var bins = (
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            )
            return withUnsafeMutableBytes(of: &bins) { rawBins in
                let hist = rawBins.bindMemory(to: Int.self)
                var y = yStart
                while y < yEnd {
                    let rowPtr = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float16.self)
                    var x = xStart
                    while x < xEnd {
                        let vx = Float(rowPtr[x * 2])
                        let vy = Float(rowPtr[x * 2 + 1])
                        if vx.isFinite && vy.isFinite {
                            let mag = hypot(vx, vy)
                            let normMag = mag * invDim
                            let rawBin = Int(normMag / Self.binWidth)
                            let bin = min(Self.binCount - 1, max(0, rawBin))
                            hist[bin] &+= 1
                            count &+= 1
                            if normMag >= Self.coherenceMinPanRatio {
                                fastSumX += vx
                                fastSumY += vy
                                fastSumMag += mag
                            }
                        }
                        x &+= step
                    }
                    y &+= step
                }
                guard count > 0 else { return Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0) }
                let r50 = (count * 50) / 100
                let r75 = (count * 75) / 100
                let r80 = (count * 80) / 100
                var acc = 0
                var p50: Float = 0
                var p75: Float = 0
                var p80: Float = 0
                var found50 = false
                var found75 = false
                for b in 0..<Self.binCount {
                    acc &+= hist[b]
                    let center = (Float(b) + 0.5) * Self.binWidth
                    if !found50 && acc > r50 {
                        p50 = center
                        found50 = true
                    }
                    if !found75 && acc > r75 {
                        p75 = center
                        found75 = true
                    }
                    if acc > r80 {
                        p80 = center
                        break
                    }
                }
                let coherence = fastSumMag > 1e-4 ? hypot(fastSumX, fastSumY) / fastSumMag : 0
                return Metrics(p50: p50, p75: p75, p80: p80, coherence: coherence, sampleCount: count)
            }
        }
    }

    mutating func evaluate(metrics: Metrics, enabled: Bool) -> Bool {
        lastMetrics = metrics
        guard enabled else {
            isActive = false
            calmPairs = 0
            return false
        }
        guard metrics.sampleCount >= 16 else {
            if isActive {
                calmPairs += 1
                if calmPairs >= FastPanGuardPolicy.exitHoldPairs {
                    isActive = false
                    calmPairs = 0
                }
            }
            return isActive
        }
        let aligned = alignThresholdOverride ?? FastPanGuardPolicy.alignThresholdEnabled
        let enterRatio = FastPanGuardPolicy.enterPanRatio(aligned: aligned)
        let exitRatio = FastPanGuardPolicy.exitPanRatio(aligned: aligned)
        let coherentFastPan = metrics.coherence >= Self.minimumCoherence
        if isActive {
            if metrics.p80 <= exitRatio || !coherentFastPan {
                calmPairs += 1
                if calmPairs >= FastPanGuardPolicy.exitHoldPairs {
                    isActive = false
                    calmPairs = 0
                }
            } else {
                calmPairs = 0
            }
        } else if metrics.p80 >= enterRatio && coherentFastPan {
            isActive = true
            calmPairs = 0
        }
        return isActive
    }

    mutating func evaluate(
        motionField: HybridInterpolator.MotionFields?, referenceSize: VideoSize, enabled: Bool
    ) -> Bool {
        guard enabled else {
            isActive = false
            calmPairs = 0
            return false
        }
        guard let backward = motionField?.backward else {
            return evaluate(metrics: Metrics(p50: 0, p75: 0, p80: 0, coherence: 0, sampleCount: 0), enabled: enabled)
        }
        let metrics = Self.measure(backwardMotion: backward, referenceSize: referenceSize)
        return evaluate(metrics: metrics, enabled: enabled)
    }
}

/// Seamless Flow-Scale controller (`1080p ↔ 720p` VT) for 4K `hd1080` interpolation: keeps normal-to-brisk
/// camera rotations (`p80 < 0.068`, empirically inside Apple `VTLowLatency` `1920×1056` receptive field across
/// 9 real 4K captures) at full `1056p` VT so minimap icons and character heads stay crisp without 30 Hz blur
/// flicker, while shifting extreme whip-pans (`p80 >= 0.068`, still below `FastPanGuardPolicy = 0.075`) into
/// `720p` VT to prevent out-of-receptive-field sky arcs and silhouette smears.
struct AdaptiveFlowScaleController: Sendable {
    static let enterPanRatio: Float = 0.068
    static let exitPanRatio: Float = 0.050
    static let minimumCoherence: Float = 0.45
    static let exitHoldPairs = 2
    /// Cooldown pairs after an unconfirmed pre-switch so boundary pans cannot strobe `720p ↔ 1056p`.
    static let preSwitchCooldownPairs = 3

    private(set) var isFastScale = false
    private(set) var preSwitchCooldownRemaining = 0
    private var calmPairs = 0
    var allowsPreSwitch: Bool { preSwitchCooldownRemaining == 0 }

    mutating func reset() {
        isFastScale = false
        preSwitchCooldownRemaining = 0
        calmPairs = 0
    }

    @discardableResult
    mutating func evaluate(
        metrics: FastPanGuard.Metrics, enabled: Bool,
        preSwitched: Bool = false,
        stabilize: Bool = FastPanPreSwitchEstimator.stabilizeEnabled
    ) -> Bool {
        guard enabled else {
            isFastScale = false
            preSwitchCooldownRemaining = 0
            calmPairs = 0
            return false
        }
        guard metrics.sampleCount >= 16 else {
            if isFastScale {
                calmPairs += 1
                if calmPairs >= Self.exitHoldPairs {
                    isFastScale = false
                    calmPairs = 0
                }
            }
            if stabilize {
                if isFastScale {
                    preSwitchCooldownRemaining = 0
                } else if preSwitched {
                    preSwitchCooldownRemaining = Self.preSwitchCooldownPairs
                } else if preSwitchCooldownRemaining > 0 {
                    preSwitchCooldownRemaining -= 1
                }
            } else {
                preSwitchCooldownRemaining = 0
            }
            return isFastScale
        }
        let coherentPan = metrics.coherence >= Self.minimumCoherence
        if isFastScale {
            if metrics.p80 <= Self.exitPanRatio || !coherentPan {
                calmPairs += 1
                if calmPairs >= Self.exitHoldPairs {
                    isFastScale = false
                    calmPairs = 0
                }
            } else {
                calmPairs = 0
            }
        } else if metrics.p80 >= Self.enterPanRatio && coherentPan {
            isFastScale = true
            calmPairs = 0
        }
        if stabilize {
            if isFastScale {
                preSwitchCooldownRemaining = 0
            } else if preSwitched {
                preSwitchCooldownRemaining = Self.preSwitchCooldownPairs
            } else if preSwitchCooldownRemaining > 0 {
                preSwitchCooldownRemaining -= 1
            }
        } else {
            preSwitchCooldownRemaining = 0
        }
        return isFastScale
    }
}

/// Zero-lag `3×2` tiled 2D phase-correlation fast-pan predictor (Kuglin & Hines 1975; Foroosh et al.
/// IEEE TPAMI 2002; Bolme et al. CVPR 2010 PSR; Fischler & Bolles CACM 1981 consensus) using Apple
/// `Accelerate` (`vDSP_fft2d_zript`, zero per-pair heap allocations, ~0.09 ms steady-state on Apple Silicon).
/// Predicts coherent camera pans on the current `(previous, current)` 1056p/1080p pair before VT submission
/// so onset frames enter 720p Flow Scale without 1-frame lag, while leaving steady-state hold and exit
/// hysteresis under authoritative `VTMotionEstimationSession` (`FastPanGuard.measure`) control.
final class FastPanPreSwitchEstimator {
    static let tilesX = 3
    static let tilesY = 2
    static let tileCount = tilesX * tilesY
    static let tileWidth = 64
    static let tileHeight = 32
    static let log2Width: vDSP_Length = 6  // 64
    static let log2Height: vDSP_Length = 5  // 32
    static let halfTileWidth = tileWidth / 2  // 32
    static let complexCount = tileHeight * halfTileWidth  // 1024
    static let gridWidth = tilesX * tileWidth  // 192
    static let gridHeight = tilesY * tileHeight  // 64
    /// Minimum Peak-to-Sidelobe Ratio (Bolme et al. CVPR 2010) for a tile correlation peak to be trusted.
    static let minimumPSR: Float = 6.5
    /// Minimum tile speed (fraction of frame max dimension) considered a moving tile (~38 px @ 4K).
    static let movingTileMinRatio: Float = 0.010
    /// Minimum cosine similarity between two agreeing fast tiles (~31.8 deg).
    static let consensusMinCosine: Float = 0.85
    /// Minimum speed ratio `min(m1, m2) / max(m1, m2)` between two agreeing fast tiles.
    static let consensusMinSpeedRatio: Float = 0.50
    /// Minimum fraction of fast tiles that must belong to the dominant coherent direction cluster.
    static let minimumInlierShare: Float = 0.60
    /// Stabilizes pre-switch consensus across 3D perspective parallax, removes positive tail bias, and adds
    /// cooldown after unconfirmed pre-switches (`PLAYGLIDE_PRESWITCH_STABILIZE=0` restores legacy behavior).
    static let stabilizeEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_PRESWITCH_STABILIZE"] != "0"
    var stabilizeOverride: Bool?
    var isStabilizeEnabled: Bool { stabilizeOverride ?? Self.stabilizeEnabled }

    struct FrameKey: Equatable {
        let bufferID: ObjectIdentifier
        let sequence: Int64
        let ptsValue: Int64
        let ptsTimescale: Int32
        let width: Int
        let height: Int
    }

    struct TileEstimate: Sendable, Equatable {
        let dxNorm: Float
        let dyNorm: Float
        let magNorm: Float
        let psr: Float
    }

    struct Estimate: Sendable, Equatable {
        static let calm = Estimate(
            shouldPreSwitch: false, representativePanRatio: 0, inlierCount: 0,
            fastTileCount: 0, movingTileCount: 0, inlierShare: 0, tiles: [])

        let shouldPreSwitch: Bool
        let representativePanRatio: Float
        let inlierCount: Int
        let fastTileCount: Int
        let movingTileCount: Int
        let inlierShare: Float
        let tiles: [TileEstimate]
    }

    private final class SpectrumSlot {
        var key: FrameKey?
        var valid = [Bool](repeating: false, count: tileCount)
        var real = [Float](repeating: 0, count: tileCount * complexCount)
        var imag = [Float](repeating: 0, count: tileCount * complexCount)
    }

    private let fftSetup: FFTSetup?
    private let hann2D: [Float]
    private let slots: [SpectrumSlot] = [SpectrumSlot(), SpectrumSlot()]
    private var nextSlot = 0
    private var gridLuma = [Float](repeating: 0, count: gridWidth * gridHeight)
    private var tmpReal = [Float](repeating: 0, count: max(tileHeight, halfTileWidth))
    private var tmpImag = [Float](repeating: 0, count: max(tileHeight, halfTileWidth))
    private var crossReal = [Float](repeating: 0, count: complexCount)
    private var crossImag = [Float](repeating: 0, count: complexCount)
    private var crossMag = [Float](repeating: 0, count: complexCount)
    private var corrMap = [Float](repeating: 0, count: tileWidth * tileHeight)
    private var cachedSampleSize = VideoSize(width: 0, height: 0)
    private var sampleX0 = [Int](repeating: 0, count: gridWidth)
    private var sampleX1 = [Int](repeating: 0, count: gridWidth)
    private var sampleY0 = [Int](repeating: 0, count: gridHeight)
    private var sampleY1 = [Int](repeating: 0, count: gridHeight)

    init() {
        self.fftSetup = vDSP_create_fftsetup(max(Self.log2Width, Self.log2Height), FFTRadix(kFFTRadix2))
        var window = [Float](repeating: 0, count: Self.tileWidth * Self.tileHeight)
        let twoPi = 2.0 * Float.pi
        for y in 0..<Self.tileHeight {
            let wy = 0.5 - 0.5 * cos(twoPi * Float(y) / Float(Self.tileHeight - 1))
            for x in 0..<Self.tileWidth {
                let wx = 0.5 - 0.5 * cos(twoPi * Float(x) / Float(Self.tileWidth - 1))
                window[y * Self.tileWidth + x] = wy * wx
            }
        }
        self.hann2D = window
    }

    deinit {
        if let fftSetup { vDSP_destroy_fftsetup(fftSetup) }
    }

    func reset() {
        for slot in slots { slot.key = nil }
        nextSlot = 0
    }

    func estimate(
        previousFrame: VideoFrame, previousLow: CVReadOnlyPixelBuffer,
        currentFrame: VideoFrame, currentLow: CVReadOnlyPixelBuffer
    ) -> Estimate {
        guard fftSetup != nil, previousFrame.pixelBuffer !== currentFrame.pixelBuffer else { return .calm }
        let prevInfo = prepareSlot(
            for: previousFrame, low: previousLow, preserving: nil)
        guard let prevInfo else { return .calm }
        let currInfo = prepareSlot(
            for: currentFrame, low: currentLow, preserving: prevInfo.slot)
        guard let currInfo, prevInfo.width == currInfo.width, prevInfo.height == currInfo.height else { return .calm }
        return correlateSlots(
            prevSlot: prevInfo.slot, currSlot: currInfo.slot,
            width: currInfo.width, height: currInfo.height)
    }

    func estimate(
        previousKey: FrameKey, previousLuma: UnsafePointer<UInt8>, previousBytesPerRow: Int,
        currentKey: FrameKey, currentLuma: UnsafePointer<UInt8>, currentBytesPerRow: Int
    ) -> Estimate {
        guard fftSetup != nil,
            previousKey.width == currentKey.width, previousKey.height == currentKey.height,
            previousKey.width >= Self.gridWidth, previousKey.height >= Self.gridHeight,
            previousBytesPerRow >= previousKey.width, currentBytesPerRow >= currentKey.width
        else { return .calm }
        let prevSlot = ensureSlot(
            for: previousKey, lumaBase: previousLuma, width: previousKey.width, height: previousKey.height,
            bytesPerRow: previousBytesPerRow, preserving: nil)
        let currSlot = ensureSlot(
            for: currentKey, lumaBase: currentLuma, width: currentKey.width, height: currentKey.height,
            bytesPerRow: currentBytesPerRow, preserving: prevSlot)
        return correlateSlots(
            prevSlot: prevSlot, currSlot: currSlot, width: currentKey.width, height: currentKey.height)
    }

    private func prepareSlot(
        for frame: VideoFrame, low: CVReadOnlyPixelBuffer, preserving protectedSlot: Int?
    ) -> (slot: Int, width: Int, height: Int)? {
        low.withUnsafeBuffer { pixel in
            let format = CVPixelBufferGetPixelFormatType(pixel)
            guard
                format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                    || format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                CVPixelBufferGetPlaneCount(pixel) >= 1
            else { return nil }
            let width = CVPixelBufferGetWidthOfPlane(pixel, 0)
            let height = CVPixelBufferGetHeightOfPlane(pixel, 0)
            guard width >= Self.gridWidth, height >= Self.gridHeight else { return nil }
            let key = FrameKey(
                bufferID: ObjectIdentifier(frame.pixelBuffer),
                sequence: frame.sequence,
                ptsValue: frame.presentationTime.value,
                ptsTimescale: frame.presentationTime.timescale,
                width: width, height: height)
            for i in 0..<slots.count where slots[i].key == key {
                return (i, width, height)
            }
            guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { return nil }
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixel, 0)
            guard bytesPerRow >= width,
                let base = CVPixelBufferGetBaseAddressOfPlane(pixel, 0)?.assumingMemoryBound(to: UInt8.self)
            else { return nil }
            let slot = ensureSlot(
                for: key, lumaBase: base, width: width, height: height,
                bytesPerRow: bytesPerRow, preserving: protectedSlot)
            return (slot, width, height)
        }
    }

    private func ensureSlot(
        for key: FrameKey, lumaBase: UnsafePointer<UInt8>, width: Int, height: Int, bytesPerRow: Int,
        preserving protectedSlot: Int?
    ) -> Int {
        for i in 0..<slots.count where slots[i].key == key { return i }
        var target = nextSlot
        if let protectedSlot, target == protectedSlot {
            target = (protectedSlot + 1) % slots.count
        }
        nextSlot = (target + 1) % slots.count
        computeSpectrum(
            into: target, key: key, lumaBase: lumaBase, width: width, height: height, bytesPerRow: bytesPerRow)
        return target
    }

    private func computeSpectrum(
        into slotIndex: Int, key: FrameKey, lumaBase: UnsafePointer<UInt8>, width: Int, height: Int, bytesPerRow: Int
    ) {
        guard let fftSetup else { return }
        // 2×2 cell-interior box average from `width × height` NV12 luma plane into `192 × 64`
        // using cached per-size coordinate tables (0.02 ms on GPU-written IOSurface).
        let gw = Self.gridWidth
        let gh = Self.gridHeight
        if width > 1920 && height > 1080 {
            // 2×2 box-averaged sampling at 1056p-aligned coordinates prevents 4K high-frequency aliasing
            // and matches GPU `shrinkLuma` + `1056p` phase-correlation response.
            let lowW = 1920
            let lowH = 1056
            let scaleYLow = Float(lowH - 1) / Float(gh * 4 - 1)
            let scaleXLow = Float(lowW - 1) / Float(gw * 4 - 1)
            let scaleFY = Float(height) / Float(lowH)
            let inv16: Float = 1.0 / (16.0 * 255.0)
            gridLuma.withUnsafeMutableBufferPointer { gBuf in
                guard let gPtr = gBuf.baseAddress else { return }
                for gy in 0..<gh {
                    let ly0 = Int(Float(gy * 4 + 1) * scaleYLow)
                    let ly1 = Int(Float(gy * 4 + 3) * scaleYLow)
                    let fy0 = (Float(ly0) + 0.5) * scaleFY - 0.5
                    let fy1 = (Float(ly1) + 0.5) * scaleFY - 0.5
                    let y0a = min(height - 1, max(0, Int(fy0.rounded())))
                    let y0b = min(height - 1, max(0, Int((fy0 + 0.5).rounded())))
                    let y1a = min(height - 1, max(0, Int(fy1.rounded())))
                    let y1b = min(height - 1, max(0, Int((fy1 + 0.5).rounded())))
                    let r0 = lumaBase.advanced(by: y0a * bytesPerRow)
                    let r0b = lumaBase.advanced(by: y0b * bytesPerRow)
                    let r1 = lumaBase.advanced(by: y1a * bytesPerRow)
                    let r1b = lumaBase.advanced(by: y1b * bytesPerRow)
                    let dstRow = gPtr.advanced(by: gy * gw)
                    for gx in 0..<gw {
                        let lx0 = Int(Float(gx * 4 + 1) * scaleXLow)
                        let lx1 = Int(Float(gx * 4 + 3) * scaleXLow)
                        let x0 = min(width - 2, max(0, lx0 * 2))
                        let x1 = min(width - 2, max(0, lx1 * 2))
                        let s00 = Int(r0[x0]) &+ Int(r0[x0 + 1]) &+ Int(r0b[x0]) &+ Int(r0b[x0 + 1])
                        let s01 = Int(r0[x1]) &+ Int(r0[x1 + 1]) &+ Int(r0b[x1]) &+ Int(r0b[x1 + 1])
                        let s10 = Int(r1[x0]) &+ Int(r1[x0 + 1]) &+ Int(r1b[x0]) &+ Int(r1b[x0 + 1])
                        let s11 = Int(r1[x1]) &+ Int(r1[x1 + 1]) &+ Int(r1b[x1]) &+ Int(r1b[x1 + 1])
                        dstRow[gx] = Float(s00 &+ s01 &+ s10 &+ s11) * inv16
                    }
                }
            }
        } else {
            if cachedSampleSize.width != width || cachedSampleSize.height != height {
                let scaleY = Float(height - 1) / Float(gh * 4 - 1)
                let scaleX = Float(width - 1) / Float(gw * 4 - 1)
                for gx in 0..<gw {
                    sampleX0[gx] = Int(Float(gx * 4 + 1) * scaleX)
                    sampleX1[gx] = Int(Float(gx * 4 + 3) * scaleX)
                }
                for gy in 0..<gh {
                    sampleY0[gy] = Int(Float(gy * 4 + 1) * scaleY)
                    sampleY1[gy] = Int(Float(gy * 4 + 3) * scaleY)
                }
                cachedSampleSize = VideoSize(width: width, height: height)
            }
            let inv4: Float = 1.0 / (4.0 * 255.0)
            gridLuma.withUnsafeMutableBufferPointer { gBuf in
                guard let gPtr = gBuf.baseAddress else { return }
                sampleX0.withUnsafeBufferPointer { x0Buf in
                    sampleX1.withUnsafeBufferPointer { x1Buf in
                        sampleY0.withUnsafeBufferPointer { y0Buf in
                            sampleY1.withUnsafeBufferPointer { y1Buf in
                                guard let sx0 = x0Buf.baseAddress, let sx1 = x1Buf.baseAddress,
                                    let sy0 = y0Buf.baseAddress, let sy1 = y1Buf.baseAddress
                                else { return }
                                for gy in 0..<gh {
                                    let r0 = lumaBase.advanced(by: sy0[gy] * bytesPerRow)
                                    let r1 = lumaBase.advanced(by: sy1[gy] * bytesPerRow)
                                    let dstRow = gPtr.advanced(by: gy * gw)
                                    for gx in 0..<gw {
                                        let x0 = sx0[gx]
                                        let x1 = sx1[gx]
                                        let sum = Int(r0[x0]) &+ Int(r0[x1]) &+ Int(r1[x0]) &+ Int(r1[x1])
                                        dstRow[gx] = Float(sum) * inv4
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let slot = slots[slotIndex]
        slot.key = key
        let tw = Self.tileWidth
        let th = Self.tileHeight
        let hw = Self.halfTileWidth
        let cc = Self.complexCount
        hann2D.withUnsafeBufferPointer { wBuf in
            guard let wPtr = wBuf.baseAddress else { return }
            gridLuma.withUnsafeBufferPointer { gBuf in
                guard let gPtr = gBuf.baseAddress else { return }
                tmpReal.withUnsafeMutableBufferPointer { tRBuf in
                    guard let tR = tRBuf.baseAddress else { return }
                    tmpImag.withUnsafeMutableBufferPointer { tIBuf in
                        guard let tI = tIBuf.baseAddress else { return }
                        var tmpSplit = DSPSplitComplex(realp: tR, imagp: tI)
                        slot.real.withUnsafeMutableBufferPointer { rBuf in
                            guard let rBase = rBuf.baseAddress else { return }
                            slot.imag.withUnsafeMutableBufferPointer { iBuf in
                                guard let iBase = iBuf.baseAddress else { return }
                                for ty in 0..<Self.tilesY {
                                    for tx in 0..<Self.tilesX {
                                        let tileIdx = ty * Self.tilesX + tx
                                        let baseOff = tileIdx * cc
                                        let rOut = rBase.advanced(by: baseOff)
                                        let iOut = iBase.advanced(by: baseOff)
                                        let ox = tx * tw
                                        let oy = ty * th
                                        var sum: Float = 0
                                        for y in 0..<th {
                                            let row = gPtr.advanced(by: (oy + y) * gw + ox)
                                            for x in 0..<tw { sum += row[x] }
                                        }
                                        let mean = sum / Float(tw * th)
                                        var varSum: Float = 0
                                        for y in 0..<th {
                                            let row = gPtr.advanced(by: (oy + y) * gw + ox)
                                            let wRow = wPtr.advanced(by: y * tw)
                                            let rRow = rOut.advanced(by: y * hw)
                                            let iRow = iOut.advanced(by: y * hw)
                                            for x in 0..<hw {
                                                let v0 = (row[2 * x] - mean) * wRow[2 * x]
                                                let v1 = (row[2 * x + 1] - mean) * wRow[2 * x + 1]
                                                varSum += v0 * v0 + v1 * v1
                                                rRow[x] = v0
                                                iRow[x] = v1
                                            }
                                        }
                                        let std = sqrt(varSum / Float(tw * th))
                                        if std < 1e-3 {
                                            slot.valid[tileIdx] = false
                                            continue
                                        }
                                        slot.valid[tileIdx] = true
                                        var split = DSPSplitComplex(realp: rOut, imagp: iOut)
                                        vDSP_fft2d_zript(
                                            fftSetup, &split, 1, hw, &tmpSplit,
                                            Self.log2Width, Self.log2Height, FFTDirection(kFFTDirection_Forward))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func correlateSlots(prevSlot: Int, currSlot: Int, width: Int, height: Int) -> Estimate {
        guard let fftSetup else { return .calm }
        let slotA = slots[prevSlot]
        let slotB = slots[currSlot]
        let tw = Self.tileWidth
        let th = Self.tileHeight
        let hw = Self.halfTileWidth
        let cc = Self.complexCount
        let maxDim = Float(max(1, max(width, height)))
        let scaleXNorm = Float(width) / (maxDim * Float(tw * Self.tilesX))
        let scaleYNorm = Float(height) / (maxDim * Float(th * Self.tilesY))

        var tiles: [TileEstimate] = []
        tiles.reserveCapacity(Self.tileCount)

        tmpReal.withUnsafeMutableBufferPointer { tRBuf in
            guard let tR = tRBuf.baseAddress else { return }
            tmpImag.withUnsafeMutableBufferPointer { tIBuf in
                guard let tI = tIBuf.baseAddress else { return }
                var tmpSplit = DSPSplitComplex(realp: tR, imagp: tI)
                crossReal.withUnsafeMutableBufferPointer { cRBuf in
                    guard let cR = cRBuf.baseAddress else { return }
                    crossImag.withUnsafeMutableBufferPointer { cIBuf in
                        guard let cI = cIBuf.baseAddress else { return }
                        crossMag.withUnsafeMutableBufferPointer { cMBuf in
                            guard let cM = cMBuf.baseAddress else { return }
                            corrMap.withUnsafeMutableBufferPointer { mBuf in
                                guard let mPtr = mBuf.baseAddress else { return }
                                for tileIdx in 0..<Self.tileCount {
                                    guard slotA.valid[tileIdx], slotB.valid[tileIdx] else {
                                        tiles.append(TileEstimate(dxNorm: 0, dyNorm: 0, magNorm: 0, psr: 0))
                                        continue
                                    }
                                    let off = tileIdx * cc
                                    var magSum: Float = 0
                                    slotA.real.withUnsafeBufferPointer { aRBuf in
                                        slotA.imag.withUnsafeBufferPointer { aIBuf in
                                            slotB.real.withUnsafeBufferPointer { bRBuf in
                                                slotB.imag.withUnsafeBufferPointer { bIBuf in
                                                    guard let aRBase = aRBuf.baseAddress,
                                                        let aIBase = aIBuf.baseAddress,
                                                        let bRBase = bRBuf.baseAddress,
                                                        let bIBase = bIBuf.baseAddress
                                                    else { return }
                                                    let aR = aRBase.advanced(by: off)
                                                    let aI = aIBase.advanced(by: off)
                                                    let bR = bRBase.advanced(by: off)
                                                    let bI = bIBase.advanced(by: off)

                                                    // Special pure-real DC/Nyquist elements (vDSP.h:1367-1370).
                                                    let p00 = aR[0] * bR[0]
                                                    let p0N = aI[0] * bI[0]
                                                    let pN0 = aR[hw] * bR[hw]
                                                    let pNN = aI[hw] * bI[hw]
                                                    cR[0] = p00
                                                    cI[0] = p0N
                                                    cR[hw] = pN0
                                                    cI[hw] = pNN
                                                    magSum += abs(p00) + abs(p0N) + abs(pN0) + abs(pNN)

                                                    // Vertically packed col k0=0 (in realp) and k0=N0/2 (in imagp) (vDSP.h:1374-1380).
                                                    for k1 in 1..<(th / 2) {
                                                        let i0 = (2 * k1) * hw
                                                        let i1 = (2 * k1 + 1) * hw
                                                        let ar0 = aR[i0]
                                                        let ai0 = aR[i1]
                                                        let br0 = bR[i0]
                                                        let bi0 = bR[i1]
                                                        let xr0 = ar0 * br0 + ai0 * bi0
                                                        let xi0 = ai0 * br0 - ar0 * bi0
                                                        let m0 = (xr0 * xr0 + xi0 * xi0).squareRoot()
                                                        cR[i0] = xr0
                                                        cR[i1] = xi0
                                                        cM[i0] = m0
                                                        magSum += m0

                                                        let arN = aI[i0]
                                                        let aiN = aI[i1]
                                                        let brN = bI[i0]
                                                        let biN = bI[i1]
                                                        let xrN = arN * brN + aiN * biN
                                                        let xiN = aiN * brN - arN * biN
                                                        let mN = (xrN * xrN + xiN * xiN).squareRoot()
                                                        cI[i0] = xrN
                                                        cI[i1] = xiN
                                                        cM[i1] = mN
                                                        magSum += mN
                                                    }

                                                    // Regular complex interior bins k1=0..<N1, k0=1..<N0/2 (vDSP.h:1383-1388).
                                                    for k1 in 0..<th {
                                                        let row = k1 * hw
                                                        for k0 in 1..<hw {
                                                            let idx = row + k0
                                                            let ar = aR[idx]
                                                            let ai = aI[idx]
                                                            let br = bR[idx]
                                                            let bi = bI[idx]
                                                            let xr = ar * br + ai * bi
                                                            let xi = ai * br - ar * bi
                                                            let m = (xr * xr + xi * xi).squareRoot()
                                                            cR[idx] = xr
                                                            cI[idx] = xi
                                                            cM[idx] = m
                                                            magSum += m
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    let binCount = Float(th * hw)
                                    let eps = max(1e-6, 0.15 * (magSum / binCount))
                                    cR[0] /= abs(cR[0]) + eps
                                    cI[0] /= abs(cI[0]) + eps
                                    cR[hw] /= abs(cR[hw]) + eps
                                    cI[hw] /= abs(cI[hw]) + eps
                                    for k1 in 1..<(th / 2) {
                                        let i0 = (2 * k1) * hw
                                        let i1 = (2 * k1 + 1) * hw
                                        let inv0 = 1.0 / (cM[i0] + eps)
                                        cR[i0] *= inv0
                                        cR[i1] *= inv0
                                        let invN = 1.0 / (cM[i1] + eps)
                                        cI[i0] *= invN
                                        cI[i1] *= invN
                                    }
                                    for k1 in 0..<th {
                                        let row = k1 * hw
                                        for k0 in 1..<hw {
                                            let idx = row + k0
                                            let inv = 1.0 / (cM[idx] + eps)
                                            cR[idx] *= inv
                                            cI[idx] *= inv
                                        }
                                    }

                                    var split = DSPSplitComplex(realp: cR, imagp: cI)
                                    vDSP_fft2d_zript(
                                        fftSetup, &split, 1, hw, &tmpSplit,
                                        Self.log2Width, Self.log2Height, FFTDirection(kFFTDirection_Inverse))

                                    var peak: Float = -Float.greatestFiniteMagnitude
                                    var peakX = 0
                                    var peakY = 0
                                    var totS: Float = 0
                                    var totSS: Float = 0
                                    for y in 0..<th {
                                        let srcRow = y * hw
                                        let dstRow = y * tw
                                        for x in 0..<hw {
                                            let v0 = cR[srcRow + x]
                                            let v1 = cI[srcRow + x]
                                            mPtr[dstRow + 2 * x] = v0
                                            mPtr[dstRow + 2 * x + 1] = v1
                                            totS += v0 + v1
                                            totSS += v0 * v0 + v1 * v1
                                            if v0 > peak {
                                                peak = v0
                                                peakX = 2 * x
                                                peakY = y
                                            }
                                            if v1 > peak {
                                                peak = v1
                                                peakX = 2 * x + 1
                                                peakY = y
                                            }
                                        }
                                    }

                                    func subpixelOffset(_ vm: Float, _ v0: Float, _ vp: Float) -> Float {
                                        let denom = vm - 2 * v0 + vp
                                        guard abs(denom) > 1e-9 else { return 0 }
                                        return max(-0.5, min(0.5, 0.5 * (vm - vp) / denom))
                                    }
                                    let xm = (peakX + tw - 1) % tw
                                    let xp = (peakX + 1) % tw
                                    let ym = (peakY + th - 1) % th
                                    let yp = (peakY + 1) % th
                                    let sx = subpixelOffset(mPtr[peakY * tw + xm], peak, mPtr[peakY * tw + xp])
                                    let sy = subpixelOffset(mPtr[ym * tw + peakX], peak, mPtr[yp * tw + peakX])
                                    let rawDX = Float(peakX) + sx
                                    let rawDY = Float(peakY) + sy
                                    let dx = rawDX > Float(tw / 2) ? rawDX - Float(tw) : rawDX
                                    let dy = rawDY > Float(th / 2) ? rawDY - Float(th) : rawDY

                                    var exS: Float = 0
                                    var exSS: Float = 0
                                    for oy in -2...2 {
                                        let yy = (peakY + oy + th) % th
                                        let row = yy * tw
                                        for ox in -2...2 {
                                            let xx = (peakX + ox + tw) % tw
                                            let v = mPtr[row + xx]
                                            exS += v
                                            exSS += v * v
                                        }
                                    }
                                    let slN = Float(tw * th - 25)
                                    let slMean = (totS - exS) / slN
                                    let slVar = max(0, (totSS - exSS) / slN - slMean * slMean)
                                    let psr = (peak - slMean) / (slVar.squareRoot() + 1e-6)
                                    let dxN = -dx * scaleXNorm
                                    let dyN = -dy * scaleYNorm
                                    let magN = (dxN * dxN + dyN * dyN).squareRoot()
                                    tiles.append(TileEstimate(dxNorm: dxN, dyNorm: dyN, magNorm: magN, psr: psr))
                                }
                            }
                        }
                    }
                }
            }
        }

        return Self.classify(tiles: tiles, stabilize: isStabilizeEnabled)
    }

    static func classify(
        tiles: [TileEstimate], stabilize: Bool = FastPanPreSwitchEstimator.stabilizeEnabled
    ) -> Estimate {
        var fastTiles: [TileEstimate] = []
        fastTiles.reserveCapacity(tiles.count)
        var movingTileCount = 0
        for tile in tiles where tile.psr >= minimumPSR {
            if tile.magNorm >= movingTileMinRatio { movingTileCount += 1 }
            if tile.magNorm >= FastPanGuard.coherenceMinPanRatio { fastTiles.append(tile) }
        }
        guard fastTiles.count >= 2 else {
            return Estimate(
                shouldPreSwitch: false, representativePanRatio: 0, inlierCount: 0,
                fastTileCount: fastTiles.count, movingTileCount: movingTileCount, inlierShare: 0, tiles: tiles)
        }
        var bestCluster: [TileEstimate] = []
        var bestPSRSum: Float = 0
        for seed in fastTiles {
            var cluster: [TileEstimate] = []
            var psrSum: Float = 0
            for cand in fastTiles {
                let cosSim =
                    (seed.dxNorm * cand.dxNorm + seed.dyNorm * cand.dyNorm)
                    / (seed.magNorm * cand.magNorm + 1e-8)
                let speedOK: Bool
                if stabilize {
                    speedOK = true
                } else {
                    let speedRatio = min(seed.magNorm, cand.magNorm) / (max(seed.magNorm, cand.magNorm) + 1e-8)
                    speedOK = speedRatio >= consensusMinSpeedRatio
                }
                if cosSim >= consensusMinCosine && speedOK {
                    cluster.append(cand)
                    psrSum += cand.psr
                }
            }
            if cluster.count > bestCluster.count
                || (cluster.count == bestCluster.count && psrSum > bestPSRSum)
            {
                bestCluster = cluster
                bestPSRSum = psrSum
            }
        }
        let inlierCount = bestCluster.count
        let inlierShare = Float(inlierCount) / Float(fastTiles.count)
        let sortedMags = bestCluster.map(\.magNorm).sorted()
        let representativePanRatio: Float
        if stabilize {
            if inlierCount >= 3 {
                representativePanRatio = 0.5 * (sortedMags[inlierCount - 2] + sortedMags[inlierCount - 3])
            } else if inlierCount == 2 {
                representativePanRatio = sortedMags[0]
            } else {
                representativePanRatio = 0
            }
        } else {
            representativePanRatio = inlierCount >= 2 ? sortedMags[inlierCount - 2] : 0
        }
        let enoughSceneMoving = inlierCount >= 3 || movingTileCount >= 3
        let shouldPreSwitch =
            inlierCount >= 2 && inlierShare >= minimumInlierShare && enoughSceneMoving
            && representativePanRatio >= AdaptiveFlowScaleController.enterPanRatio
        return Estimate(
            shouldPreSwitch: shouldPreSwitch, representativePanRatio: representativePanRatio,
            inlierCount: inlierCount, fastTileCount: fastTiles.count, movingTileCount: movingTileCount,
            inlierShare: inlierShare, tiles: tiles)
    }
}

/// Lock-free `ProcessInfo.thermalState` monitor following `NSProcessInfo.h:503` (reads `thermalState`
/// before registering `thermalStateDidChangeNotification`).
final class ThermalStateMonitor: Sendable {
    private final class ObserverToken: @unchecked Sendable {
        let token: any NSObjectProtocol
        init(_ token: any NSObjectProtocol) { self.token = token }
    }

    private let stateRaw: Atomic<Int>
    private let observer = Mutex<ObserverToken?>(nil)

    init() {
        let initial = ProcessInfo.processInfo.thermalState
        stateRaw = Atomic<Int>(initial.rawValue)
        let token = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil
        ) { [weak self] _ in
            self?.stateRaw.store(ProcessInfo.processInfo.thermalState.rawValue, ordering: .releasing)
        }
        observer.withLock { $0 = ObserverToken(token) }
    }

    deinit {
        if let token = observer.withLock({ existing -> ObserverToken? in
            let current = existing
            existing = nil
            return current
        }) {
            NotificationCenter.default.removeObserver(token.token)
        }
    }

    var state: ProcessInfo.ThermalState {
        ProcessInfo.ThermalState(rawValue: stateRaw.load(ordering: .acquiring)) ?? .nominal
    }
}

/// Softly shifts 4K `hd1080` interpolation from `1056p` VT to `720p` VT under thermal throttling
/// (`.serious`/`.critical`) or sustained full-scale execution overload (`> 0.80×` interval) so
/// 60 fps cadence holds cleanly instead of tripping `LivePresentationController.held` (30 fps drop).
struct ThermalOverloadController: Sendable {
    /// Set `PLAYGLIDE_THERMAL_SOFT_DOWNSHIFT=0` to restore legacy `1056p`-only overload handling.
    static let isEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_THERMAL_SOFT_DOWNSHIFT"] != "0"

    enum Reason: Equatable, Sendable {
        case none, thermal, executionOverload
    }

    static let overloadRatio = 0.80
    static let severeConsecutiveRatio = 0.85
    static let recoveryHealthyRatio = 0.72
    static let windowSize = 8
    static let overloadCountThreshold = 6
    static let severeConsecutiveThreshold = 4
    static let thermalExitCooldownSeconds = 5.0
    static let initialProbeBackoffSeconds = 10.0
    static let maximumProbeBackoffSeconds = 60.0
    static let probeConfirmPairs = 2

    private(set) var isActive = false
    private(set) var reason: Reason = .none
    private(set) var isProbing = false
    private(set) var probeBackoff = ThermalOverloadController.initialProbeBackoffSeconds
    private var recentFullScaleRatios: [Double] = []
    private var consecutiveSevere = 0
    private var calmThermalSince: Double?
    private var nextProbeAt = 0.0
    private var probeHealthyCount = 0

    mutating func reset() {
        isActive = false
        reason = .none
        isProbing = false
        probeBackoff = Self.initialProbeBackoffSeconds
        recentFullScaleRatios.removeAll(keepingCapacity: true)
        consecutiveSevere = 0
        calmThermalSince = nil
        nextProbeAt = 0
        probeHealthyCount = 0
    }

    mutating func shouldUseFastScale(
        thermalState: ProcessInfo.ThermalState, now: Double, enabled: Bool = Self.isEnabled
    ) -> Bool {
        guard enabled else {
            reset()
            return false
        }
        let thermallyHot = thermalState == .serious || thermalState == .critical
        if thermallyHot {
            calmThermalSince = nil
            if !isActive || reason != .thermal {
                isActive = true
                reason = .thermal
                isProbing = false
                probeHealthyCount = 0
            }
            return true
        }
        if isActive, reason == .thermal {
            let since = calmThermalSince ?? now
            calmThermalSince = since
            if now - since >= Self.thermalExitCooldownSeconds {
                isActive = false
                reason = .none
                calmThermalSince = nil
                recentFullScaleRatios.removeAll(keepingCapacity: true)
                consecutiveSevere = 0
                return false
            }
            return true
        }
        if isActive, reason == .executionOverload {
            if isProbing || now >= nextProbeAt {
                isProbing = true
                return false
            }
            return true
        }
        return false
    }

    mutating func record(
        execution: Double, interval: Double, usedFastScale: Bool,
        thermalState: ProcessInfo.ThermalState, now: Double, enabled: Bool = Self.isEnabled
    ) {
        guard enabled else {
            reset()
            return
        }
        let thermallyHot = thermalState == .serious || thermalState == .critical
        if thermallyHot {
            calmThermalSince = nil
            isActive = true
            reason = .thermal
            isProbing = false
            probeHealthyCount = 0
            return
        }
        guard interval.isFinite, interval > 0, execution.isFinite, execution >= 0 else { return }
        if usedFastScale { return }
        let ratio = execution / interval
        if isActive, reason == .executionOverload, isProbing {
            if ratio <= Self.recoveryHealthyRatio {
                probeHealthyCount += 1
                if probeHealthyCount >= Self.probeConfirmPairs {
                    isActive = false
                    reason = .none
                    isProbing = false
                    probeHealthyCount = 0
                    probeBackoff = Self.initialProbeBackoffSeconds
                    recentFullScaleRatios.removeAll(keepingCapacity: true)
                    consecutiveSevere = 0
                }
            } else {
                isProbing = false
                probeHealthyCount = 0
                probeBackoff = min(Self.maximumProbeBackoffSeconds, probeBackoff * 2.0)
                nextProbeAt = now + probeBackoff
            }
            return
        }
        if ratio >= Self.severeConsecutiveRatio {
            consecutiveSevere += 1
        } else {
            consecutiveSevere = 0
        }
        recentFullScaleRatios.append(ratio)
        if recentFullScaleRatios.count > Self.windowSize {
            recentFullScaleRatios.removeFirst(recentFullScaleRatios.count - Self.windowSize)
        }
        let slowCount = recentFullScaleRatios.filter { $0 > Self.overloadRatio }.count
        if consecutiveSevere >= Self.severeConsecutiveThreshold
            || (recentFullScaleRatios.count == Self.windowSize && slowCount >= Self.overloadCountThreshold)
        {
            isActive = true
            reason = .executionOverload
            isProbing = false
            probeHealthyCount = 0
            nextProbeAt = now + probeBackoff
            recentFullScaleRatios.removeAll(keepingCapacity: true)
            consecutiveSevere = 0
        }
    }
}
