import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import Metal
import MetalFX
import Synchronization
import os

struct DeferredHybridUnavailableError: Error {}

/// Fit the complete window content to the actual drawable, removing only padding
/// added by the capture canvas. Browser controls and source-owned black bars remain content.
func fittedPreviewImage(_ image: CIImage, inputSize: VideoSize, contentRect: CGRect?, bounds: CGRect) -> CIImage {
    var content = image
    if let contentRect {
        let scale = CGAffineTransform(
            scaleX: image.extent.width / CGFloat(inputSize.width),
            y: image.extent.height / CGFloat(inputSize.height))
        let rect = contentRect.applying(scale)
            .offsetBy(dx: image.extent.minX, dy: image.extent.minY).intersection(image.extent)
        if !rect.isNull, !rect.isEmpty { content = image.cropped(to: rect) }
    }
    let source = content.extent
    let factor = min(bounds.width / source.width, bounds.height / source.height)
    let normalized = content.transformed(by: CGAffineTransform(translationX: -source.minX, y: -source.minY))
    let scaled: CIImage
    if factor < 0.9999 {
        scaled = normalized.applyingFilter(
            "CILanczosScaleTransform", parameters: [kCIInputScaleKey: factor, kCIInputAspectRatioKey: 1])
    } else {
        scaled = normalized.transformed(by: CGAffineTransform(scaleX: factor, y: factor))
    }
    let target = CGRect(
        x: bounds.midX - source.width * factor / 2, y: bounds.midY - source.height * factor / 2,
        width: source.width * factor, height: source.height * factor)
    return scaled.transformed(by: CGAffineTransform(translationX: target.minX, y: target.minY)).cropped(to: target)
        .composited(over: CIImage(color: .black).cropped(to: bounds)).cropped(to: bounds)
}

/// Owned by one executor and Metal queue. Native 1:1/upscaled frames render directly to
/// framebufferOnly drawables via Metal without Core Image or intermediate 4K copies; downsampled
/// or non-standard color inputs use bounded private Core Image caches presented via a RenderPass.
final class PreviewImageRenderer {
    private struct RenderStateKey: Equatable {
        let chromaJBU: Bool
        let suppressCAS: Bool
        let hybridShaderSpec: Bool
        let identityLowFix: Bool
        let bgraHybridParity: Bool
        let rcasHDRTextGuard: Bool
        let tpdfDither: Bool
        let hdr10SmoothToe: Bool
        let hdr10BT2390SDR: Bool
        let globalRCAS: Float
        let tripleExactPhase: Bool?
    }
    private struct Key: Equatable {
        let frame: UUID
        let generation: UUID
        let compare: Bool
        let size: VideoSize
        let format: UInt
        let hdrModeBits: Int
        let renderState: RenderStateKey
    }
    private struct OriginalKey: Equatable {
        let generation: UUID
        let sequence: Int64
        let buffer: ObjectIdentifier
        let content: CGRect?
        let canvas: VideoSize
        let format: UInt
        let isHDR10PQ: Bool
    }
    private struct SourceUniforms {
        var fitRect: SIMD4<Float>
        var fitMax: SIMD4<Float>
        var uvRect: SIMD4<Float>
        var clampRect: SIMD4<Float>
        var flags: SIMD4<Float>
    }
    private struct PreviewUniforms {
        var primary: SourceUniforms
        var original: SourceUniforms
        var split: SIMD4<Float>
        var post: SIMD4<Float>
    }
    private struct HybridPreviewUniforms {
        var primary: SourceUniforms
        var split: SIMD4<Float>
        var offsets: SIMD4<Float>
        var weights: SIMD4<Float>
        var post: SIMD4<Float>
    }
    private struct PreviewSpecialization: Hashable {
        let windowAA: Bool
        let hasRCAS: Bool
        let hdrMode: UInt32
        let colorMode: UInt32
        let primaryIsNV12: Bool
        let hdr10Deband: Bool
        let ditherEnabled: Bool
        let chromaJBU: Bool
        let tpdfDither: Bool
        let hdr10SmoothToe: Bool
    }
    private struct PreviewPipelineKey: Hashable {
        let format: UInt
        let specialization: PreviewSpecialization?
    }
    private struct ExtendedHybridSpecialization: Hashable {
        let preVTApplied: Bool
        let exactPhase: Bool
        let hasCAS: Bool
        let rcasHDRTextGuard: Bool
    }
    private struct HybridSpecialization: Hashable {
        let compare: Bool
        let windowAA: Bool
        let hasRCAS: Bool
        let hdrMode: UInt32
        let colorMode: UInt32
        let hdr10Deband: Bool
        let ditherEnabled: Bool
        let spatialMovingDetail: Bool
        let identityLow: Bool
        let vtBorderGuard: Bool
        let sameMotionLowSize: Bool
        let chromaJBU: Bool
        let tpdfDither: Bool
        let hdr10SmoothToe: Bool
        let extended: ExtendedHybridSpecialization?
    }
    private struct HybridPipelineKey: Hashable {
        let format: UInt
        let hasMotion: Bool
        let hasAnchorMap: Bool
        let isBGRA: Bool
        let specialization: HybridSpecialization?
    }
    private struct SelectMotionKey: Hashable {
        let hasForwardMotion: Bool
        let sampleMid: Bool
    }
    private struct MetalSource {
        let primary: any MTLTexture
        let chroma: (any MTLTexture)?
        let views: [CVMetalTexture]
        let size: VideoSize
        let contentRect: CGRect?
        let isNV12: Bool
        let needsRec709ToSRGB: Bool
        var isHDR10PQ = false
        /// Normalized offset from chroma texel centers to the sample positions of the surface's 4:2:0 siting.
        var chromaOffset = SIMD2<Float>(0, 0)
    }
    private final class RetainedMetalTextures: @unchecked Sendable {
        let views: [CVMetalTexture]
        init(_ views: [CVMetalTexture]) { self.views = views }
    }
    private final class InFlightTextureCounter: Sendable {
        private let count = Mutex<Int>(0)
        var value: Int { count.withLock { $0 } }
        func increment(by delta: Int) { count.withLock { $0 += delta } }
        func decrement(by delta: Int) { count.withLock { $0 = max(0, $0 - delta) } }
    }

    /// Strict ITU-R BT.2100 reference PQ decode without shadow gamma crush or chroma boost.
    static var hdr10ReferencePQEnabled: Bool { HDRDisplayStyle.defaultStyle == .reference }
    static func hdr10ShaderModeBits(referencePQ: Bool) -> Int {
        referencePQ ? 3 : 2
    }
    /// Optional 5-tap overshoot-clamped RCAS applied symmetrically to original and midpoint frames
    /// (`PLAYGLIDE_GLOBAL_RCAS=0.0..1.0`; unset or `0` disables).
    static let globalRCASStrength: Float = RCASSharpnessPolicy.envOverride ?? 0
    /// ITU-R BT.2100-2 / BT.2408-7 calibrated HDR10 PQ RCAS `textGuard` (`[0.32, 0.44]`);
    /// `PLAYGLIDE_RCAS_HDR_TEXT_GUARD=0` restores legacy SDR `[0.55, 0.75]` thresholds.
    static let rcasHDRTextGuardEnabled: Bool = RCASSharpnessPolicy.hdrTextGuardEnabled
    /// Suppresses pre-MetalFX hybrid CAS (`u.weights.z`) when MetalFX Spatial upscaling is active so
    /// interpolated midpoints and original frames undergo symmetric single-stage post-upscale sharpening
    /// (`PLAYGLIDE_SPATIAL_SYMMETRIC_SHARPEN=0` restores legacy pre-MetalFX CAS for single-binary ABBA).
    static let spatialSymmetricSharpenEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_SPATIAL_SYMMETRIC_SHARPEN"] != "0"
    /// Luma-guided 2×2 Joint Bilateral 4:2:0 → 4:4:4 chroma upsampling (Kopf et al. SIGGRAPH 2007)
    /// with 8×-scaled FP16 2×2 hull-escape CCLM; default ON (`PLAYGLIDE_CHROMA_JBU=0` restores exact
    /// bilinear baseline for single-binary ABBA).
    static let chromaJBUEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_CHROMA_JBU"] != "0"
    /// Specializes `preVTApplied`, `exactPhaseActive`, `hasCAS`, and `rcasHDRTextGuard` as MSL
    /// `function_constant(31..35)` in `previewHybridFragment` to shrink live register pressure on
    /// Apple Silicon SIMD32 (`PLAYGLIDE_HYBRID_SHADER_SPEC=0` restores runtime flags).
    static let hybridShaderSpecEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HYBRID_SHADER_SPEC"] != "0"
    /// Brings `previewHybridBGRAFragment` into parity with `previewHybridFragment` (reverts unintended
    /// Phase 9 `0.65×` single-side damp, aligns CAS/RCAS/Catmull-Rom, and enables `function_constant`
    /// specialization). Default ON (`PLAYGLIDE_BGRA_HYBRID_PARITY=0` restores legacy unspecialized BGRA path).
    static let bgraHybridParityEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_BGRA_HYBRID_PARITY"] != "0"
    /// Single-IGN Vlachos/Jimenez inverse-CDF 2-LSB TPDF dither with exact 0.0/1.0 endpoint masking,
    /// FP32 finalization/output, and 8-bit `.bgra8Unorm` non-integer output dithering
    /// (`PLAYGLIDE_TPDF_DITHER=0` restores legacy phase-locked half-LSB dither and 8-bit gating).
    static let tpdfDitherEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_TPDF_DITHER"] != "0"
    /// C² quartic dark-toe (`K=0.12`, `s0=0.25`) + C¹ `smoothstep` chroma boost + FP32 `powr(1.10)`
    /// for `.enhanced` HDR10 output decode (`PLAYGLIDE_HDR10_SMOOTH_TOE=0` restores legacy FP16 C⁰ curve).
    static let hdr10SmoothToeEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_HDR10_SMOOTH_TOE"] != "0"
    /// Skips prewarming 4 unused inline `previewSelectMotion` compute PSOs (`3.55s` cold-start cost on M3 Max;
    /// still compiled lazily on demand) and prewarms the `fast720` Pre-VT hybrid variant instead
    /// (`PLAYGLIDE_TRIM_PREWARM_PSO=0` restores legacy prewarm set).
    static let trimPrewarmPSOEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_TRIM_PREWARM_PSO"] != "0"
    /// Propagates `preVTHUDInpaintApplied` (`32768`) into inline `previewSelectMotion` fallback so panning
    /// flat skies match precomputed `selectMotion` (`PLAYGLIDE_INLINE_PREVT_FLAG=0` restores legacy behavior).
    static let inlinePreVTFlagEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_INLINE_PREVT_FLAG"] != "0"

    static func effectiveHybridSharpenStrength(recipeSharpen: Float, suppressCAS: Bool) -> Float {
        suppressCAS ? 0 : recipeSharpen
    }

    private let device: any MTLDevice
    private let context: CIContext
    private let caching: Bool
    private let prefersDirectDownsampling: Bool
    private let spatialPrecision: SpatialUpscaler.Precision
    private let renderLibrary: (any MTLLibrary)?
    private(set) var loadedFromPrecompiledMetallib = false
    private let textureCache: CVMetalTextureCache?
    private var renderPipelines: [PreviewPipelineKey: any MTLRenderPipelineState] = [:]
    private var hybridRenderPipelines: [HybridPipelineKey: any MTLRenderPipelineState] = [:]
    private var selectMotionPipelines: [SelectMotionKey: any MTLComputePipelineState] = [:]
    private var hybridMotionDetailTexture: (any MTLTexture)?
    private var hybridMotionDetailFrameID: UUID?
    private var hybridMotionDetailHasForward = false
    private var hybridMotionDetailExactPhase = false
    private var hybridMotionDetailFlags = 0
    private(set) var selectMotionDispatches = 0
    private(set) var precomputedMotionUses = 0
    private(set) var pipelineCreations = 0
    private var spatial: SpatialUpscaler?
    var activeSpatialPixelFormat: MTLPixelFormat? { spatial?.activePixelFormat }
    private var texture: (any MTLTexture)?
    private var key: Key?
    private var writer: (any MTLCommandBuffer)?
    private var originalTexture: (any MTLTexture)?
    private var originalKey: OriginalKey?
    private var originalWriter: (any MTLCommandBuffer)?
    private var textureCacheFlushCounter = 0
    private(set) var directRenders = 0
    private(set) var fullRenders = 0
    private(set) var cacheHits = 0
    private(set) var originalRenders = 0
    private(set) var originalCacheHits = 0
    private(set) var spatialUpscales = 0
    private(set) var deferredHybridFallbacks = 0
    private(set) var deferredHybridFallbackFailures = 0
    private let inFlightTextureCounter = InFlightTextureCounter()
    var inFlightTextureViewCount: Int { inFlightTextureCounter.value }
    private(set) var lastRetainedTextureViewCount = 0
    /// Test hook to inject CVMetalTexture mapping failures without altering production behavior.
    var failTextureMapping: ((CVPixelBuffer, Int) -> Bool)?
    /// Optional overrides for deterministic GPU tests without mutating process environment variables.
    var globalRCASOverride: Float?
    /// Enables ITU-R BT.2390-11 §5.4.1 maxRGB Hermite EETF (LW = 1000 nits, Lmax = 203 nits)
    /// and analytical Y709-anchored constant-hue Rec.709 gamut clip for HDR10→SDR display
    /// (`colorMode = 8`). Native `.bgr10a2Unorm` HDR10 PQ fullscreen (`colorMode = 0`) is 0-LSB untouched.
    /// Set `PLAYGLIDE_HDR10_BT2390_SDR=0` to restore legacy scalar knee (`colorMode = 4`).
    static let hdr10BT2390SDREnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_HDR10_BT2390_SDR"] != "0"

    var hdr10BT2390SDROverride: Bool?
    var rcasHDRTextGuardOverride: Bool?
    var chromaJBUOverride: Bool?
    var hybridShaderSpecOverride: Bool?
    var identityLowFixOverride: Bool?
    var bgraHybridParityOverride: Bool?
    var tpdfDitherOverride: Bool?
    var hdr10SmoothToeOverride: Bool?
    var trimPrewarmPSOOverride: Bool?
    var inlinePreVTFlagOverride: Bool?
    var hdr10ReferencePQOverride: Bool?
    var spatialSymmetricSharpenOverride: Bool?
    var windowMotionEstimationOverride: Bool?
    var tripleExactPhaseOverride: Bool?
    var inlineAnchorChromaOverride: Bool?
    private var resolvedReferencePQ: Bool { hdr10ReferencePQOverride ?? Self.hdr10ReferencePQEnabled }
    private var resolvedRCASHDRTextGuard: Bool {
        rcasHDRTextGuardOverride ?? Self.rcasHDRTextGuardEnabled
    }
    private var resolvedChromaJBU: Bool { chromaJBUOverride ?? Self.chromaJBUEnabled }
    private var resolvedHybridShaderSpec: Bool {
        hybridShaderSpecOverride ?? Self.hybridShaderSpecEnabled
    }
    private var resolvedIdentityLowFix: Bool {
        identityLowFixOverride ?? HybridInterpolator.identityLowFixEnabled
    }
    private var resolvedBGRAHybridParity: Bool {
        bgraHybridParityOverride ?? Self.bgraHybridParityEnabled
    }
    private var resolvedTPDFDither: Bool { tpdfDitherOverride ?? Self.tpdfDitherEnabled }
    private var resolvedHDR10SmoothToe: Bool { hdr10SmoothToeOverride ?? Self.hdr10SmoothToeEnabled }
    private var resolvedHDR10BT2390SDR: Bool { hdr10BT2390SDROverride ?? Self.hdr10BT2390SDREnabled }
    private var resolvedTrimPrewarmPSO: Bool { trimPrewarmPSOOverride ?? Self.trimPrewarmPSOEnabled }
    private var resolvedInlinePreVTFlag: Bool { inlinePreVTFlagOverride ?? Self.inlinePreVTFlagEnabled }
    private func currentRenderStateKey(suppressCAS: Bool) -> RenderStateKey {
        RenderStateKey(
            chromaJBU: resolvedChromaJBU,
            suppressCAS: suppressCAS,
            hybridShaderSpec: resolvedHybridShaderSpec,
            identityLowFix: resolvedIdentityLowFix,
            bgraHybridParity: resolvedBGRAHybridParity,
            rcasHDRTextGuard: resolvedRCASHDRTextGuard,
            tpdfDither: resolvedTPDFDither,
            hdr10SmoothToe: resolvedHDR10SmoothToe,
            hdr10BT2390SDR: resolvedHDR10BT2390SDR,
            globalRCAS: globalRCASOverride ?? Self.globalRCASStrength,
            tripleExactPhase: tripleExactPhaseOverride)
    }
    /// The frame whose MetalFX output is still in the upscaler's output texture.
    private var spatialKey: Key?
    private var reusedSpatialOutput = false

    private static let logger = Logger(subsystem: "com.eliosxie.PlayGlide", category: "PreviewImageRenderer")
    private(set) var shaderLoadErrorDescription: String?

    init(
        device: any MTLDevice, context: CIContext, caching: Bool = true, prefersDirectDownsampling: Bool = true,
        spatialPrecision: SpatialUpscaler.Precision = .unorm10
    ) {
        self.device = device
        self.context = context
        self.caching = caching
        self.prefersDirectDownsampling = prefersDirectDownsampling
        self.spatialPrecision = spatialPrecision
        do {
            let loaded = try MetalLibraryLoader.loadLibrary(
                device: device,
                requiredFunctions: [
                    "previewVertex", "previewFragment", "previewSelectMotion", "previewHybridFragment",
                    "previewHybridBGRAFragment",
                ],
                shaderFile: "PreviewShaders.metal")
            renderLibrary = loaded.library
            loadedFromPrecompiledMetallib = loaded.precompiled
            shaderLoadErrorDescription = nil
        } catch {
            renderLibrary = nil
            loadedFromPrecompiledMetallib = false
            shaderLoadErrorDescription = String(describing: error)
            let message = error.localizedDescription
            Self.logger.error("Failed to load PreviewShaders Metal library: \(message, privacy: .public)")
        }
        var cache: CVMetalTextureCache?
        let attributes = [kCVMetalTextureCacheMaximumTextureAgeKey as String: 1.0] as CFDictionary
        if CVMetalTextureCacheCreate(nil, attributes, device, nil, &cache) == kCVReturnSuccess {
            textureCache = cache
        } else {
            textureCache = nil
        }
    }

    func reset() {
        texture = nil
        key = nil
        writer = nil
        originalTexture = nil
        originalKey = nil
        originalWriter = nil
        spatial = nil
        spatialKey = nil
        hybridMotionDetailTexture = nil
        hybridMotionDetailFrameID = nil
        hybridMotionDetailFlags = 0
        textureCacheFlushCounter = 0
        if let textureCache { CVMetalTextureCacheFlush(textureCache, 0) }
    }

    func flushTextureCacheIfDue() {
        guard let textureCache else { return }
        textureCacheFlushCounter &+= 1
        if textureCacheFlushCounter >= 60 {
            textureCacheFlushCounter = 0
            CVMetalTextureCacheFlush(textureCache, 0)
        }
    }

    private func retainTextureViews(_ views: [CVMetalTexture], untilCompleted command: any MTLCommandBuffer) {
        lastRetainedTextureViewCount = views.count
        guard !views.isEmpty else { return }
        let count = views.count
        let counter = inFlightTextureCounter
        counter.increment(by: count)
        let retained = RetainedMetalTextures(views)
        command.addCompletedHandler { _ in
            withExtendedLifetime(retained) {}
            counter.decrement(by: count)
        }
    }

    @discardableResult
    func encode(
        _ frame: PresentationFrame, compare: Bool, pqOutput: Bool = false, linearEDROutput: Bool = false,
        to destination: any MTLTexture,
        command: any MTLCommandBuffer
    ) throws -> Bool {
        let size = VideoSize(width: destination.width, height: destination.height)
        let isHDR10Input =
            frame.hybridRecipe?.isHDR10PQ
            ?? frame.video.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
        let hdrBits = isHDR10Input ? Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
        let suppressCASForKey =
            frame.spatial && (spatialSymmetricSharpenOverride ?? Self.spatialSymmetricSharpenEnabled)
        let next = Key(
            frame: frame.id, generation: frame.generation, compare: compare, size: size,
            format: destination.pixelFormat.rawValue, hdrModeBits: hdrBits,
            renderState: currentRenderStateKey(suppressCAS: suppressCASForKey))
        var pendingViews: [CVMetalTexture] = []
        if let recipe = frame.hybridRecipe {
            if !frame.spatial,
                try encodeDeferredHybrid(
                    frame, recipe: recipe, compare: compare, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                    to: destination, size: size,
                    command: command, retainedViews: &pendingViews)
            {
                retainTextureViews(pendingViews, untilCompleted: command)
                key = nil
                writer = nil
                directRenders += 1
                fullRenders += 1
                return false
            }
            if frame.spatial,
                try encodeDeferredHybridSpatial(
                    frame, recipe: recipe, compare: compare, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                    to: destination, command: command,
                    retainedViews: &pendingViews)
            {
                retainTextureViews(pendingViews, untilCompleted: command)
                key = nil
                writer = nil
                directRenders += 1
                if reusedSpatialOutput { cacheHits += 1 } else { fullRenders += 1 }
                return reusedSpatialOutput
            }
            if try encodeDeferredHybridFallback(
                frame, recipe: recipe, compare: compare, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                to: destination, size: size,
                command: command, retainedViews: &pendingViews)
            {
                retainTextureViews(pendingViews, untilCompleted: command)
                key = nil
                writer = nil
                deferredHybridFallbacks += 1
                directRenders += 1
                if reusedSpatialOutput { cacheHits += 1 } else { fullRenders += 1 }
                return reusedSpatialOutput
            }
            deferredHybridFallbackFailures += 1
            throw DeferredHybridUnavailableError()
        }
        let downsampling = requiresCoreImageDownsampling(frame, compare: compare, output: size)
        if !downsampling,
            try encodeDirectMetal(
                frame, compare: compare, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                to: destination, size: size, command: command,
                retainedViews: &pendingViews)
        {
            retainTextureViews(pendingViews, untilCompleted: command)
            key = nil
            writer = nil
            directRenders += 1
            // A redraw of the same frame reads the previous MetalFX output instead of upscaling again.
            if reusedSpatialOutput { cacheHits += 1 } else { fullRenders += 1 }
            return reusedSpatialOutput
        }
        lastRetainedTextureViewCount = 0
        let reusable =
            writer.map { $0.status == .committed || $0.status == .scheduled || $0.status == .completed } ?? false
        if caching, key == next, reusable, let texture {
            try presentCachedTexture(
                texture, isHDR10PQ: isHDR10Input, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                to: destination, command: command)
            cacheHits += 1
            return true
        }
        key = nil
        writer = nil
        var completed = false
        defer {
            if !completed {
                key = nil
                writer = nil
                originalKey = nil
                originalWriter = nil
            }
        }
        let ciFormat: MTLPixelFormat =
            (isHDR10Input || destination.pixelFormat == .bgr10a2Unorm || destination.pixelFormat == .rgba16Float)
            ? .rgba16Float : destination.pixelFormat
        let ciColorSpace = isHDR10Input ? PixelConverter.itur2100PQ : PixelConverter.sRGB
        let intermediate: (any MTLTexture)?
        if caching, size.pixels <= InputPreset.uhd4K.size.pixels {
            if texture?.width != size.width || texture?.height != size.height
                || texture?.pixelFormat != ciFormat
            {
                texture = makeIntermediateTexture(size: size, format: ciFormat)
            }
            intermediate = texture
        } else {
            texture = nil
            intermediate =
                !isHDR10Input && !pqOutput && !linearEDROutput && destination.usage.contains(.shaderWrite)
                    && destination.pixelFormat == ciFormat
                ? nil : makeIntermediateTexture(size: size, format: ciFormat)
        }
        let target = intermediate ?? destination
        let video = frame.video
        var image = video.pixelBuffer.withUnsafeBuffer { CIImage(cvPixelBuffer: $0) }
        if frame.spatial {
            if spatial == nil { spatial = SpatialUpscaler(device: device, precision: spatialPrecision) }
            guard let spatial else {
                throw PipelineError(AppText("Spatial 资源不可用", "MetalFX Spatial resources are unavailable."))
            }
            // The Core Image path overwrites the shared MetalFX output.
            spatialKey = nil
            image = try spatial.encode(
                image, input: video.size, output: frame.outputSize, context: context, command: command,
                hdr10PQ: isHDR10Input)
        }
        let bounds = CGRect(x: 0, y: 0, width: size.width, height: size.height)
        let fitted = fittedPreviewImage(image, inputSize: video.size, contentRect: video.contentRect, bounds: bounds)
        if compare {
            let left = CGRect(x: bounds.minX, y: bounds.minY, width: floor(bounds.width / 2), height: bounds.height)
            let right = CGRect(x: left.maxX, y: bounds.minY, width: bounds.maxX - left.maxX, height: bounds.height)
            let content = video.contentRect?.size ?? CGSize(width: video.size.width, height: video.size.height)
            let splitDownsampling =
                content.width * image.extent.width / CGFloat(video.size.width) > bounds.width + 0.01
                || content.height * image.extent.height / CGFloat(video.size.height) > bounds.height + 0.01
            if splitDownsampling {
                try encodeOriginal(
                    frame, bounds: bounds, left: left, colorSpace: ciColorSpace, isHDR10PQ: isHDR10Input,
                    to: target, command: command)
                // Restrict the destination before Core Image plans expensive Lanczos intermediates.
                // Both halves retain full-canvas coordinates; the scene is never squeezed or duplicated.
                try render(
                    fitted, region: right, to: target, at: right.origin, colorSpace: ciColorSpace, command: command)
            } else {
                // At native size there are no downsampling intermediates to save. A fused
                // composite is cheaper than two render tasks and an extra cached-half copy.
                let original = frame.original
                let originalImage = original.pixelBuffer.withUnsafeBuffer { CIImage(cvPixelBuffer: $0) }
                let fittedOriginal = fittedPreviewImage(
                    originalImage, inputSize: original.size, contentRect: original.contentRect, bounds: bounds)
                let combined = fittedOriginal.cropped(to: left).composited(over: fitted).cropped(to: bounds)
                try render(combined, region: bounds, to: target, at: .zero, colorSpace: ciColorSpace, command: command)
            }
        } else {
            try render(fitted, region: bounds, to: target, at: .zero, colorSpace: ciColorSpace, command: command)
        }
        if let intermediate {
            try presentCachedTexture(
                intermediate, isHDR10PQ: isHDR10Input, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
                to: destination, command: command)
            if texture != nil {
                key = next
                writer = command
            }
        }
        completed = true
        fullRenders += 1
        return false
    }

    private func requiresCoreImageDownsampling(_ frame: PresentationFrame, compare: Bool, output: VideoSize) -> Bool {
        // Direct Metal uses a 4-tap bilinear supersample (4×4 texel footprint) down to 0.35×, avoiding
        // 60 fps Core Image Lanczos GPU/CPU overhead in windowed 4K playback; smaller thumbnails keep Lanczos.
        let threshold: CGFloat = prefersDirectDownsampling ? 0.35 : 0.9999
        let videoContent =
            frame.video.contentRect?.size ?? CGSize(width: frame.video.size.width, height: frame.video.size.height)
        let effectiveWidth =
            frame.spatial
            ? videoContent.width * CGFloat(frame.outputSize.width) / CGFloat(frame.video.size.width)
            : videoContent.width
        let effectiveHeight =
            frame.spatial
            ? videoContent.height * CGFloat(frame.outputSize.height) / CGFloat(frame.video.size.height)
            : videoContent.height
        let videoFactor = min(CGFloat(output.width) / effectiveWidth, CGFloat(output.height) / effectiveHeight)
        if videoFactor < threshold { return true }
        if compare {
            let originalContent =
                frame.original.contentRect?.size
                ?? CGSize(width: frame.original.size.width, height: frame.original.size.height)
            let originalFactor = min(
                CGFloat(output.width) / originalContent.width, CGFloat(output.height) / originalContent.height)
            if originalFactor < threshold { return true }
        }
        return false
    }

    private func encodeDeferredHybridFallback(
        _ frame: PresentationFrame, recipe: HybridPreviewRecipe, compare: Bool, pqOutput: Bool,
        linearEDROutput: Bool = false,
        to destination: any MTLTexture, size: VideoSize, command: any MTLCommandBuffer,
        retainedViews: inout [CVMetalTexture]
    ) throws -> Bool {
        let scaledRect: CGRect?
        if let rect = frame.video.contentRect, recipe.inputSize.width > 0, recipe.inputSize.height > 0 {
            let scaleX = CGFloat(recipe.lowSize.width) / CGFloat(recipe.inputSize.width)
            let scaleY = CGFloat(recipe.lowSize.height) / CGFloat(recipe.inputSize.height)
            scaledRect = CGRect(
                x: rect.minX * scaleX, y: rect.minY * scaleY,
                width: rect.width * scaleX, height: rect.height * scaleY)
        } else {
            scaledRect = nil
        }
        let midpointVideo = VideoFrame(
            pixelBuffer: recipe.midpoint, presentationTime: frame.video.presentationTime,
            duration: frame.video.duration, sequence: frame.video.sequence, arrivalTime: frame.video.arrivalTime,
            contentRect: scaledRect, windowStamp: frame.video.windowStamp)
        let fallbackFrame = PresentationFrame(
            generation: frame.generation, video: midpointVideo, original: frame.original, generated: frame.generated,
            outputSize: frame.outputSize, spatial: frame.spatial, presentationDelay: frame.presentationDelay,
            displayIntervalHint: frame.displayIntervalHint, readyTime: frame.readyTime, timing: frame.timing,
            timelineRevision: frame.timelineRevision)
        return try encodeDirectMetal(
            fallbackFrame, compare: compare, pqOutput: pqOutput, linearEDROutput: linearEDROutput,
            hdr10Override: recipe.isHDR10PQ,
            to: destination, size: size, command: command, retainedViews: &retainedViews)
    }

    private func encodeDirectMetal(
        _ frame: PresentationFrame, compare: Bool, pqOutput: Bool, linearEDROutput: Bool = false,
        hdr10Override: Bool? = nil,
        to destination: any MTLTexture, size: VideoSize, command: any MTLCommandBuffer,
        retainedViews: inout [CVMetalTexture]
    ) throws -> Bool {
        reusedSpatialOutput = false
        guard renderLibrary != nil else { return false }
        guard let rawVideo = metalSource(for: frame.video, hdr10Override: hdr10Override) else { return false }
        let originalSource: MetalSource?
        if compare {
            guard let mappedOriginal = metalSource(for: frame.original) else { return false }
            originalSource = mappedOriginal
        } else {
            originalSource = nil
        }

        let primarySource: MetalSource
        if frame.spatial {
            if spatial == nil { spatial = SpatialUpscaler(device: device, precision: spatialPrecision) }
            guard let spatial else {
                throw PipelineError(AppText("Spatial 资源不可用", "MetalFX Spatial resources are unavailable."))
            }
            let resources = try spatial.prepare(input: frame.video.size, output: frame.outputSize)
            // Earlier command buffers on this serial queue wrote the output; Metal orders the read after them.
            let spatialHDRBits = rawVideo.isHDR10PQ ? Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
            let suppressCASForKey = spatialSymmetricSharpenOverride ?? Self.spatialSymmetricSharpenEnabled
            let spatialNext = Key(
                frame: frame.id, generation: frame.generation, compare: false, size: frame.outputSize,
                format: resources.output.pixelFormat.rawValue, hdrModeBits: spatialHDRBits,
                renderState: currentRenderStateKey(suppressCAS: suppressCASForKey))
            reusedSpatialOutput = spatialKey == spatialNext
            if !reusedSpatialOutput {
                spatialKey = nil
                // Convert source pixels into perceptual sRGB for MetalFX without invoking Core Image.
                let fullSource = MetalSource(
                    primary: rawVideo.primary, chroma: rawVideo.chroma, views: rawVideo.views,
                    size: rawVideo.size, contentRect: nil, isNV12: rawVideo.isNV12,
                    needsRec709ToSRGB: rawVideo.needsRec709ToSRGB, isHDR10PQ: rawVideo.isHDR10PQ,
                    chromaOffset: rawVideo.chromaOffset)
                guard
                    try drawPass(
                        primary: fullSource, original: nil, compare: false,
                        pqOutput: rawVideo.isHDR10PQ,
                        suppressDither: spatialPrecision != .unorm8, suppressRCAS: true, suppressDeband: false,
                        to: resources.input, command: command)
                else { return false }
                resources.scaler.encode(commandBuffer: command)
                spatialKey = spatialNext
                spatialUpscales += 1
            }
            let scaledContent: CGRect?
            if let rect = frame.video.contentRect {
                let scaleX = CGFloat(frame.outputSize.width) / CGFloat(frame.video.size.width)
                let scaleY = CGFloat(frame.outputSize.height) / CGFloat(frame.video.size.height)
                scaledContent = CGRect(
                    x: rect.minX * scaleX, y: rect.minY * scaleY,
                    width: rect.width * scaleX, height: rect.height * scaleY)
            } else {
                scaledContent = nil
            }
            primarySource = MetalSource(
                primary: resources.output, chroma: nil, views: [],
                size: frame.outputSize, contentRect: scaledContent, isNV12: false, needsRec709ToSRGB: false,
                isHDR10PQ: rawVideo.isHDR10PQ)
        } else {
            primarySource = rawVideo
        }

        guard
            try drawPass(
                primary: primarySource, original: originalSource, compare: compare, pqOutput: pqOutput,
                linearEDROutput: linearEDROutput,
                to: destination, command: command)
        else { return false }
        if !frame.spatial || !reusedSpatialOutput {
            retainedViews.append(contentsOf: rawVideo.views)
        }
        if let originalSource {
            retainedViews.append(contentsOf: originalSource.views)
        }
        return true
    }

    private func metalSource(for frame: VideoFrame, hdr10Override: Bool? = nil) -> MetalSource? {
        guard let textureCache else { return nil }
        var result: MetalSource?
        frame.pixelBuffer.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetIOSurface(pixel) != nil else { return }
            let pixelFormat = CVPixelBufferGetPixelFormatType(pixel)
            if pixelFormat == kCVPixelFormatType_32BGRA {
                let needsRec709: Bool
                let isHDR10 = hdr10Override ?? PixelConverter.isHDR10PQ(pixel)
                if isHDR10 {
                    needsRec709 = false
                } else if let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil) {
                    if CFEqual(colorSpace, PixelConverter.rec709) {
                        needsRec709 = true
                    } else if CFEqual(colorSpace, PixelConverter.sRGB) {
                        needsRec709 = false
                    } else {
                        return
                    }
                } else if let transfer = CVBufferCopyAttachment(pixel, kCVImageBufferTransferFunctionKey, nil)
                    as? String
                {
                    if transfer == kCVImageBufferTransferFunction_ITU_R_709_2 as String {
                        needsRec709 = true
                    } else if transfer == kCVImageBufferTransferFunction_sRGB as String {
                        needsRec709 = false
                    } else {
                        return
                    }
                } else {
                    needsRec709 = false
                }
                guard
                    let view = mapTexture(
                        pixel, cache: textureCache, format: .bgra8Unorm, width: frame.size.width,
                        height: frame.size.height, plane: 0),
                    let tex = CVMetalTextureGetTexture(view)
                else { return }
                result = MetalSource(
                    primary: tex, chroma: nil, views: [view], size: frame.size, contentRect: frame.contentRect,
                    isNV12: false, needsRec709ToSRGB: needsRec709, isHDR10PQ: isHDR10)
            } else if pixelFormat == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
                let isHDR10 = hdr10Override ?? PixelConverter.isHDR10PQ(pixel)
                let matrix = CVBufferCopyAttachment(pixel, kCVImageBufferYCbCrMatrixKey, nil) as? String
                let validColor: Bool
                if isHDR10 {
                    validColor =
                        matrix == nil
                        || matrix == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String
                        || matrix == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String
                } else if let colorSpace = CVBufferCopyAttachment(pixel, kCVImageBufferCGColorSpaceKey, nil),
                    CFEqual(colorSpace, PixelConverter.rec709),
                    matrix == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String
                {
                    validColor = true
                } else {
                    validColor = false
                }
                guard CVPixelBufferGetPlaneCount(pixel) == 2,
                    validColor,
                    ((CVBufferCopyAttachment(pixel, kCVImageBufferFieldCountKey, nil) as? NSNumber)?.intValue ?? 1)
                        == 1,
                    let siting = PixelConverter.chromaSitingOffset(of: pixel)
                else { return }
                let chromaWidth = frame.size.width / 2
                let chromaHeight = frame.size.height / 2
                guard frame.size.width.isMultiple(of: 2), frame.size.height.isMultiple(of: 2),
                    CVPixelBufferGetWidthOfPlane(pixel, 0) == frame.size.width,
                    CVPixelBufferGetHeightOfPlane(pixel, 0) == frame.size.height,
                    CVPixelBufferGetWidthOfPlane(pixel, 1) == chromaWidth,
                    CVPixelBufferGetHeightOfPlane(pixel, 1) == chromaHeight,
                    let lumaView = mapTexture(
                        pixel, cache: textureCache, format: .r8Unorm, width: frame.size.width,
                        height: frame.size.height, plane: 0),
                    let chromaView = mapTexture(
                        pixel, cache: textureCache, format: .rg8Unorm, width: chromaWidth, height: chromaHeight,
                        plane: 1),
                    let luma = CVMetalTextureGetTexture(lumaView),
                    let chroma = CVMetalTextureGetTexture(chromaView)
                else { return }
                result = MetalSource(
                    primary: luma, chroma: chroma, views: [lumaView, chromaView], size: frame.size,
                    contentRect: frame.contentRect, isNV12: true, needsRec709ToSRGB: !isHDR10,
                    isHDR10PQ: isHDR10,
                    chromaOffset: siting / SIMD2(Float(frame.size.width), Float(frame.size.height)))
            }
        }
        return result
    }

    private func mapTexture(
        _ pixel: CVPixelBuffer, cache: CVMetalTextureCache, format: MTLPixelFormat, width: Int, height: Int, plane: Int
    ) -> CVMetalTexture? {
        if failTextureMapping?(pixel, plane) == true { return nil }
        var view: CVMetalTexture?
        let attributes = [kCVMetalTextureUsage as String: MTLTextureUsage.shaderRead.rawValue] as CFDictionary
        guard
            CVMetalTextureCacheCreateTextureFromImage(
                nil, cache, pixel, attributes, format, width, height, plane, &view) == kCVReturnSuccess
        else { return nil }
        return view
    }

    private func sourceUniforms(
        for source: MetalSource, outputSize: VideoSize, pqOutput: Bool = false, linearEDROutput: Bool = false
    ) -> SourceUniforms {
        let full = CGRect(x: 0, y: 0, width: source.size.width, height: source.size.height)
        let crop: CGRect
        if let rect = source.contentRect?.intersection(full), !rect.isNull, !rect.isEmpty {
            crop = rect
        } else {
            crop = full
        }
        let outW = Double(outputSize.width)
        let outH = Double(outputSize.height)
        let factor = min(outW / crop.width, outH / crop.height)
        let fitW = crop.width * factor
        let fitH = crop.height * factor
        let fitX = (outW - fitW) * 0.5
        let fitY = (outH - fitH) * 0.5

        // Convert Core Image bottom-left contentRect to Metal top-left normalized UV coordinates.
        let srcW = Double(source.size.width)
        let srcH = Double(source.size.height)
        let uMin = crop.minX / srcW
        let uSpan = crop.width / srcW
        let vMin = (srcH - crop.maxY) / srcH
        let vSpan = crop.height / srcH
        let insetU = min(0.5 / Double(source.primary.width), uSpan * 0.5)
        let insetV = min(0.5 / Double(source.primary.height), vSpan * 0.5)
        let downscaling = factor < 0.9999
        let sampleOffsetU = downscaling ? Float(0.25 * uSpan / fitW) : 0
        let sampleOffsetV = downscaling ? Float(0.25 * vSpan / fitH) : 0
        let colorMode: Float
        if source.isHDR10PQ {
            if linearEDROutput {
                colorMode = 5
            } else {
                colorMode = pqOutput ? 0 : (resolvedHDR10BT2390SDR ? 8 : 4)
            }
        } else if linearEDROutput {
            colorMode = source.needsRec709ToSRGB ? 7 : 6
        } else if pqOutput {
            colorMode = source.needsRec709ToSRGB ? 3 : 2
        } else {
            colorMode = source.needsRec709ToSRGB ? 1 : 0
        }
        return SourceUniforms(
            fitRect: SIMD4<Float>(Float(fitX), Float(fitY), Float(1.0 / fitW), Float(1.0 / fitH)),
            fitMax: SIMD4<Float>(Float(fitX + fitW), Float(fitY + fitH), sampleOffsetU, sampleOffsetV),
            uvRect: SIMD4<Float>(Float(uMin), Float(vMin), Float(uSpan), Float(vSpan)),
            clampRect: SIMD4<Float>(
                Float(uMin + insetU), Float(vMin + insetV), Float(uMin + uSpan - insetU), Float(vMin + vSpan - insetV)),
            flags: SIMD4<Float>(
                source.isNV12
                    ? (source.isHDR10PQ ? Float(Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) + 1) : 1)
                    : (source.isHDR10PQ ? -1 : 0),
                colorMode,
                source.chromaOffset.x, source.chromaOffset.y))
    }

    private func drawPass(
        primary: MetalSource, original: MetalSource?, compare: Bool,
        pqOutput: Bool, linearEDROutput: Bool = false, suppressDither: Bool = false, suppressRCAS: Bool = false,
        suppressDeband: Bool = false,
        to destination: any MTLTexture, command: any MTLCommandBuffer
    ) throws -> Bool {
        let outputSize = VideoSize(width: destination.width, height: destination.height)
        let primaryUniforms = sourceUniforms(
            for: primary, outputSize: outputSize, pqOutput: pqOutput, linearEDROutput: linearEDROutput)
        let originalUniforms =
            original.map {
                sourceUniforms(for: $0, outputSize: outputSize, pqOutput: pqOutput, linearEDROutput: linearEDROutput)
            } ?? primaryUniforms
        let rcasStrength = suppressRCAS ? 0 : min(1, max(0, globalRCASOverride ?? Self.globalRCASStrength))
        let tpdfDither = resolvedTPDFDither
        let hdr10SmoothToe = resolvedHDR10SmoothToe
        let ditherScale: Float
        let usesNonInteger8BitDither =
            tpdfDither && destination.pixelFormat == .bgra8Unorm
            && (rcasStrength > 0.001 || primaryUniforms.fitMax.z > 0)
        let usesDither =
            !suppressDither
            && (pqOutput || primary.needsRec709ToSRGB || primary.isHDR10PQ
                || usesNonInteger8BitDither
                || (compare && ((original?.needsRec709ToSRGB ?? false) || (original?.isHDR10PQ ?? false))))
        if usesDither {
            if destination.pixelFormat == .bgra8Unorm {
                ditherScale = Float(1.0 / 255.0)
            } else if destination.pixelFormat == .bgr10a2Unorm || destination.pixelFormat == .rgb10a2Unorm {
                ditherScale = Float(1.0 / 1023.0)
            } else {
                ditherScale = 0
            }
        } else {
            ditherScale = 0
        }
        let hdr10Deband = !suppressDeband
        let previewSpec: PreviewSpecialization?
        if !compare {
            let hdrMode: UInt32 =
                primaryUniforms.flags.x > 1.5 ? UInt32(primaryUniforms.flags.x - 0.5) : 0
            previewSpec = PreviewSpecialization(
                windowAA: primaryUniforms.fitMax.z > 0,
                hasRCAS: rcasStrength > 0.001,
                hdrMode: hdrMode,
                colorMode: UInt32(primaryUniforms.flags.y.rounded()),
                primaryIsNV12: primaryUniforms.flags.x > 0.5,
                hdr10Deband: hdr10Deband,
                ditherEnabled: ditherScale > 0,
                chromaJBU: resolvedChromaJBU,
                tpdfDither: tpdfDither,
                hdr10SmoothToe: hdr10SmoothToe)
        } else {
            previewSpec = nil
        }
        guard let pipeline = try renderPipeline(for: destination.pixelFormat, specialization: previewSpec) else {
            return false
        }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = destination
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: descriptor) else {
            throw PipelineError(AppText("无法编码 Metal 预览渲染", "Could not encode Metal preview rendering."))
        }
        let postFlags: Float = Float(
            (hdr10Deband ? 2 : 0) | (resolvedRCASHDRTextGuard ? 4 : 0) | (resolvedChromaJBU ? 8 : 0)
                | (tpdfDither ? 32 : 0) | (hdr10SmoothToe ? 64 : 0))
        var uniforms = PreviewUniforms(
            primary: primaryUniforms, original: originalUniforms,
            split: SIMD4<Float>(compare ? 1 : 0, floor(Float(destination.width) * 0.5), ditherScale, 0),
            post: SIMD4<Float>(rcasStrength, postFlags, 0, 0))
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(primary.primary, index: 0)
        encoder.setFragmentTexture(primary.chroma ?? primary.primary, index: 1)
        encoder.setFragmentTexture(original?.primary ?? primary.primary, index: 2)
        encoder.setFragmentTexture(original?.chroma ?? original?.primary ?? primary.primary, index: 3)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<PreviewUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    private func presentCachedTexture(
        _ source: any MTLTexture, isHDR10PQ: Bool = false, pqOutput: Bool, linearEDROutput: Bool = false,
        to destination: any MTLTexture, command: any MTLCommandBuffer
    ) throws {
        if renderLibrary != nil {
            let cached = MetalSource(
                primary: source, chroma: nil, views: [],
                size: VideoSize(width: source.width, height: source.height), contentRect: nil,
                isNV12: false, needsRec709ToSRGB: false, isHDR10PQ: isHDR10PQ)
            if try drawPass(
                primary: cached, original: nil, compare: false, pqOutput: pqOutput,
                linearEDROutput: linearEDROutput,
                to: destination, command: command)
            {
                return
            }
        }
        try copy(source, to: destination, command: command)
    }

    private func encodeDeferredHybridSpatial(
        _ frame: PresentationFrame, recipe: HybridPreviewRecipe, compare: Bool, pqOutput: Bool,
        linearEDROutput: Bool = false,
        to destination: any MTLTexture, command: any MTLCommandBuffer, retainedViews: inout [CVMetalTexture]
    ) throws -> Bool {
        reusedSpatialOutput = false
        guard renderLibrary != nil else { return false }
        let originalSource: MetalSource?
        if compare {
            guard let mappedOriginal = metalSource(for: frame.original) else { return false }
            originalSource = mappedOriginal
        } else {
            originalSource = nil
        }
        if spatial == nil { spatial = SpatialUpscaler(device: device, precision: spatialPrecision) }
        guard let spatial else {
            throw PipelineError(AppText("Spatial 资源不可用", "MetalFX Spatial resources are unavailable."))
        }
        let resources = try spatial.prepare(input: recipe.inputSize, output: frame.outputSize)
        let spatialHDRBits = recipe.isHDR10PQ ? Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
        let suppressCASForKey = spatialSymmetricSharpenOverride ?? Self.spatialSymmetricSharpenEnabled
        let spatialNext = Key(
            frame: frame.id, generation: frame.generation, compare: false, size: frame.outputSize,
            format: resources.output.pixelFormat.rawValue, hdrModeBits: spatialHDRBits,
            renderState: currentRenderStateKey(suppressCAS: suppressCASForKey))
        reusedSpatialOutput = spatialKey == spatialNext
        var spatialInputViews: [CVMetalTexture] = []
        if !reusedSpatialOutput {
            spatialKey = nil
            let suppressCAS = spatialSymmetricSharpenOverride ?? Self.spatialSymmetricSharpenEnabled
            guard
                try encodeDeferredHybrid(
                    frame, recipe: recipe, compare: false, pqOutput: recipe.isHDR10PQ, to: resources.input,
                    size: recipe.inputSize, ignoreContentRect: true, suppressDither: spatialPrecision != .unorm8,
                    suppressRCAS: true, suppressCAS: suppressCAS, suppressDeband: false,
                    command: command, retainedViews: &spatialInputViews)
            else { return false }
            resources.scaler.encode(commandBuffer: command)
            spatialKey = spatialNext
            spatialUpscales += 1
        }
        let scaledContent: CGRect?
        if let rect = frame.video.contentRect {
            let scaleX = CGFloat(frame.outputSize.width) / CGFloat(recipe.inputSize.width)
            let scaleY = CGFloat(frame.outputSize.height) / CGFloat(recipe.inputSize.height)
            scaledContent = CGRect(
                x: rect.minX * scaleX, y: rect.minY * scaleY,
                width: rect.width * scaleX, height: rect.height * scaleY)
        } else {
            scaledContent = nil
        }
        let primarySource = MetalSource(
            primary: resources.output, chroma: nil, views: [],
            size: frame.outputSize, contentRect: scaledContent, isNV12: false, needsRec709ToSRGB: false,
            isHDR10PQ: recipe.isHDR10PQ)
        guard
            try drawPass(
                primary: primarySource, original: originalSource, compare: compare, pqOutput: pqOutput,
                linearEDROutput: linearEDROutput,
                to: destination, command: command)
        else { return false }
        retainedViews.append(contentsOf: spatialInputViews)
        if let originalSource {
            retainedViews.append(contentsOf: originalSource.views)
        }
        return true
    }

    private func encodeDeferredHybrid(
        _ frame: PresentationFrame, recipe: HybridPreviewRecipe, compare: Bool, pqOutput: Bool,
        linearEDROutput: Bool = false,
        to destination: any MTLTexture, size: VideoSize, ignoreContentRect: Bool = false,
        suppressDither: Bool = false, suppressRCAS: Bool = false, suppressCAS: Bool = false,
        suppressDeband: Bool = false,
        command: any MTLCommandBuffer,
        retainedViews: inout [CVMetalTexture]
    ) throws -> Bool {
        guard let textureCache else { return false }
        let contentRect = ignoreContentRect ? nil : frame.video.contentRect
        let prevVideo = VideoFrame(
            pixelBuffer: recipe.previous, presentationTime: frame.video.presentationTime,
            duration: frame.video.duration, sequence: frame.video.sequence, arrivalTime: frame.video.arrivalTime,
            contentRect: contentRect)
        let currVideo = VideoFrame(
            pixelBuffer: recipe.current, presentationTime: frame.video.presentationTime,
            duration: frame.video.duration, sequence: frame.video.sequence, arrivalTime: frame.video.arrivalTime,
            contentRect: contentRect)
        guard let srcA = metalSource(for: prevVideo), let srcB = metalSource(for: currVideo) else { return false }
        if recipe.isBGRA {
            guard !srcA.isNV12, !srcB.isNV12 else { return false }
        } else {
            guard srcA.chroma != nil, srcB.chroma != nil else { return false }
        }
        func mapNV12Planes(_ buffer: CVReadOnlyPixelBuffer, size: VideoSize) -> (
            luma: any MTLTexture, chroma: any MTLTexture, views: [CVMetalTexture]
        )? {
            var mapped: (any MTLTexture, any MTLTexture, [CVMetalTexture])?
            buffer.withUnsafeBuffer { pixel in
                let half = VideoSize(width: size.width / 2, height: size.height / 2)
                guard
                    let yView = mapTexture(
                        pixel, cache: textureCache, format: .r8Unorm, width: size.width, height: size.height, plane: 0),
                    let uvView = mapTexture(
                        pixel, cache: textureCache, format: .rg8Unorm, width: half.width, height: half.height, plane: 1),
                    let yTex = CVMetalTextureGetTexture(yView),
                    let uvTex = CVMetalTextureGetTexture(uvView)
                else { return }
                mapped = (yTex, uvTex, [yView, uvView])
            }
            return mapped
        }
        guard let lowA = mapNV12Planes(recipe.previousLow, size: recipe.lowSize),
            let lowB = mapNV12Planes(recipe.currentLow, size: recipe.lowSize),
            let lowMid = mapNV12Planes(recipe.midpoint, size: recipe.lowSize)
        else { return false }
        var retainedSelectViews = false
        var motionView: CVMetalTexture?
        var forwardMotionView: CVMetalTexture?
        var activeMotionDetailTexture: (any MTLTexture)?
        let primaryUniforms = sourceUniforms(
            for: srcA, outputSize: size, pqOutput: pqOutput, linearEDROutput: linearEDROutput)
        let tpdfDither = resolvedTPDFDither
        let hdr10SmoothToe = resolvedHDR10SmoothToe
        let ditherScale: Float
        let usesDither =
            !suppressDither
            && (pqOutput || srcA.needsRec709ToSRGB || srcA.isHDR10PQ
                || (tpdfDither && destination.pixelFormat == .bgra8Unorm))
        if usesDither {
            if destination.pixelFormat == .bgra8Unorm {
                ditherScale = Float(1.0 / 255.0)
            } else if destination.pixelFormat == .bgr10a2Unorm || destination.pixelFormat == .rgb10a2Unorm {
                ditherScale = Float(1.0 / 1023.0)
            } else {
                ditherScale = 0
            }
        } else {
            ditherScale = 0
        }
        let stabilizesSpatialDetail = frame.spatial
        let rcasStrength = suppressRCAS ? 0 : min(1, max(0, globalRCASOverride ?? Self.globalRCASStrength))
        let hdr10Deband = !suppressDeband
        let postFlags: Float = Float(
            (hdr10Deband ? 2 : 0) | (resolvedRCASHDRTextGuard ? 4 : 0) | (resolvedChromaJBU ? 8 : 0)
                | (resolvedBGRAHybridParity ? 16 : 0) | (tpdfDither ? 32 : 0) | (hdr10SmoothToe ? 64 : 0))
        let identityLow = recipe.lowSize == recipe.inputSize
        let windowAA = primaryUniforms.fitMax.z > 0
        let hdrMode: UInt32 =
            primaryUniforms.flags.x > 1.5 ? UInt32(primaryUniforms.flags.x - 0.5) : 0
        let colorMode = UInt32(primaryUniforms.flags.y.rounded())
        let effectiveVTBorderGuard = (recipe.lowSize.height & 15) != 0
        let effectiveExactPhase = HybridInterpolator.needsExactPhaseCorrection(
            phase: recipe.phase, enabled: tripleExactPhaseOverride ?? recipe.exactPhaseCorrection)
        let effectiveSelectFlags = HybridInterpolator.selectMotionFeatureFlags(
            inlineAnchorChroma: inlineAnchorChromaOverride ?? HybridInterpolator.inlineAnchorChromaEnabled)
        let effectiveComposeFlags = HybridInterpolator.composeFeatureFlags(identityLowFix: resolvedIdentityLowFix)
        let hasSelectOverride = inlineAnchorChromaOverride != nil
        let canUsePrecomputed =
            !hasSelectOverride
            && (tripleExactPhaseOverride == nil || effectiveExactPhase == recipe.exactPhaseCorrection)
        let effectiveSharpenStrength = Self.effectiveHybridSharpenStrength(
            recipeSharpen: recipe.sharpenStrength, suppressCAS: suppressCAS)
        let extendedSpec: ExtendedHybridSpecialization? =
            resolvedHybridShaderSpec
            ? ExtendedHybridSpecialization(
                preVTApplied: recipe.preVTHUDInpaintApplied,
                exactPhase: effectiveExactPhase,
                hasCAS: effectiveSharpenStrength > 0.0005,
                rcasHDRTextGuard: resolvedRCASHDRTextGuard)
            : nil
        func makeHybridSpec(hasMotion: Bool) -> HybridSpecialization? {
            guard !recipe.isBGRA || resolvedBGRAHybridParity else { return nil }
            let sameMotionLowSize =
                hasMotion && recipe.selectSize == recipe.lowSize && !identityLow && !windowAA && !effectiveExactPhase
            return HybridSpecialization(
                compare: compare,
                windowAA: windowAA,
                hasRCAS: rcasStrength > 0.001,
                hdrMode: hdrMode,
                colorMode: colorMode,
                hdr10Deband: recipe.isBGRA ? false : hdr10Deband,
                ditherEnabled: ditherScale > 0,
                spatialMovingDetail: recipe.isBGRA ? false : (stabilizesSpatialDetail && hasMotion),
                identityLow: identityLow,
                vtBorderGuard: effectiveVTBorderGuard,
                sameMotionLowSize: sameMotionLowSize,
                chromaJBU: recipe.isBGRA ? false : resolvedChromaJBU,
                tpdfDither: tpdfDither,
                hdr10SmoothToe: hdr10SmoothToe,
                extended: extendedSpec)
        }
        let allowMotion =
            !recipe.isBGRA || (windowMotionEstimationOverride ?? HybridInterpolator.windowMotionEstimationEnabled)
        var useMotion = false
        var activeAnchorMapTexture: (any MTLTexture)?
        if allowMotion, canUsePrecomputed, let precomputed = recipe.precomputedMotionDetail,
            precomputed.isValid(forDevice: device.registryID)
        {
            command.encodeWaitForEvent(precomputed.event, value: precomputed.signalValue)
            command.addCompletedHandler { _ in withExtendedLifetime(precomputed) {} }
            activeMotionDetailTexture = precomputed.texture
            if !recipe.isBGRA, let anchorTex = precomputed.anchorTexture {
                activeAnchorMapTexture = anchorTex
            }
            precomputedMotionUses += 1
            useMotion = true
        } else if allowMotion {
            if let backward = recipe.motionBackward {
                backward.withUnsafeBuffer { pixel in
                    guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else {
                        return
                    }
                    let w = CVPixelBufferGetWidth(pixel)
                    let h = CVPixelBufferGetHeight(pixel)
                    motionView = mapTexture(
                        pixel, cache: textureCache, format: .rg16Float, width: w, height: h, plane: 0)
                }
            }
            if let forward = recipe.motionForward {
                forward.withUnsafeBuffer { pixel in
                    guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_TwoComponent16Half else {
                        return
                    }
                    let w = CVPixelBufferGetWidth(pixel)
                    let h = CVPixelBufferGetHeight(pixel)
                    forwardMotionView = mapTexture(
                        pixel, cache: textureCache, format: .rg16Float, width: w, height: h, plane: 0)
                }
            }
            let motionTexture = motionView.flatMap { CVMetalTextureGetTexture($0) }
            let forwardMotionTexture = forwardMotionView.flatMap { CVMetalTextureGetTexture($0) }
            if let motionTexture {
                if hybridMotionDetailTexture?.width != recipe.selectSize.width
                    || hybridMotionDetailTexture?.height != recipe.selectSize.height
                {
                    let desc = MTLTextureDescriptor.texture2DDescriptor(
                        pixelFormat: .rgba16Float, width: recipe.selectSize.width, height: recipe.selectSize.height,
                        mipmapped: false)
                    desc.storageMode = .private
                    desc.usage = [.shaderRead, .shaderWrite]
                    hybridMotionDetailTexture = device.makeTexture(descriptor: desc)
                    hybridMotionDetailFrameID = nil
                    hybridMotionDetailFlags = 0
                }
                let hasForward = forwardMotionTexture != nil
                let hdrBits = recipe.isHDR10PQ ? Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
                let preVTBits = (resolvedInlinePreVTFlag && recipe.preVTHUDInpaintApplied) ? 32768 : 0
                let motionFlags = hdrBits | preVTBits | (effectiveExactPhase ? 131072 : 0) | effectiveSelectFlags
                if hybridMotionDetailTexture != nil,
                    hybridMotionDetailFrameID == frame.id, hybridMotionDetailHasForward == hasForward,
                    hybridMotionDetailExactPhase == effectiveExactPhase,
                    hybridMotionDetailFlags == motionFlags
                {
                    activeMotionDetailTexture = hybridMotionDetailTexture
                    useMotion = true
                } else if let detailTex = hybridMotionDetailTexture,
                    (try hybridRenderPipeline(
                        for: destination.pixelFormat, hasMotion: true, isBGRA: recipe.isBGRA,
                        specialization: makeHybridSpec(hasMotion: true))) != nil,
                    let selectPipeline = try selectMotionPipeline(
                        hasForwardMotion: hasForward, sampleMid: recipe.selectSize != recipe.lowSize),
                    let select = command.makeComputeCommandEncoder()
                {
                    var weights = SIMD4<Float>(
                        recipe.phase, recipe.restoresStaticPixels ? 1 : 0, recipe.sharpenStrength,
                        Float(recipe.motionSize.width))
                    var motionParams = SIMD4<Float>(
                        1 / Float(recipe.motionSize.width), 1 / Float(recipe.motionSize.height),
                        Float(recipe.motionSize.width) / Float(recipe.forwardMotionSize.width),
                        Float(motionFlags))
                    let selectLowA: (luma: any MTLTexture, chroma: any MTLTexture, views: [CVMetalTexture])
                    let selectLowB: (luma: any MTLTexture, chroma: any MTLTexture, views: [CVMetalTexture])
                    if let sp = recipe.selectPreviousLow, let sc = recipe.selectCurrentLow,
                        let ss = recipe.selectLowSize,
                        let mappedA = mapNV12Planes(sp, size: ss),
                        let mappedB = mapNV12Planes(sc, size: ss)
                    {
                        selectLowA = mappedA
                        selectLowB = mappedB
                        retainedViews.append(contentsOf: mappedA.views)
                        retainedViews.append(contentsOf: mappedB.views)
                    } else {
                        selectLowA = lowA
                        selectLowB = lowB
                    }
                    select.setComputePipelineState(selectPipeline)
                    select.setTexture(selectLowA.luma, index: 0)
                    select.setTexture(selectLowA.chroma, index: 1)
                    select.setTexture(selectLowB.luma, index: 2)
                    select.setTexture(selectLowB.chroma, index: 3)
                    select.setTexture(lowMid.luma, index: 4)
                    select.setTexture(motionTexture, index: 5)
                    select.setTexture(detailTex, index: 6)
                    if let forwardMotionTexture { select.setTexture(forwardMotionTexture, index: 7) }
                    select.setTexture(recipe.isBGRA ? selectLowA.luma : srcA.primary, index: 8)
                    select.setTexture(recipe.isBGRA ? selectLowB.luma : srcB.primary, index: 9)
                    if recipe.selectSize != recipe.lowSize && HybridInterpolator.chromaticRescueEnabled {
                        select.setTexture(lowMid.chroma, index: 10)
                    }
                    select.setBytes(&weights, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                    select.setBytes(&motionParams, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    select.dispatchThreads(
                        MTLSize(width: recipe.selectSize.width, height: recipe.selectSize.height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    select.endEncoding()
                    retainedViews.append(contentsOf: lowA.views)
                    retainedViews.append(contentsOf: lowB.views)
                    retainedViews.append(contentsOf: lowMid.views)
                    if let motionView { retainedViews.append(motionView) }
                    if let forwardMotionView { retainedViews.append(forwardMotionView) }
                    retainedSelectViews = true
                    hybridMotionDetailFrameID = frame.id
                    hybridMotionDetailHasForward = hasForward
                    hybridMotionDetailExactPhase = effectiveExactPhase
                    hybridMotionDetailFlags = motionFlags
                    selectMotionDispatches += 1
                    activeMotionDetailTexture = detailTex
                    useMotion = true
                }
            }
        }
        let useAnchorMap = useMotion && activeAnchorMapTexture != nil
        guard
            let pipeline = try hybridRenderPipeline(
                for: destination.pixelFormat, hasMotion: useMotion, hasAnchorMap: useAnchorMap, isBGRA: recipe.isBGRA,
                specialization: makeHybridSpec(hasMotion: useMotion))
        else {
            return false
        }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = destination
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: descriptor) else {
            throw PipelineError(AppText("无法编码融合混合预览渲染", "Could not encode fused hybrid preview rendering."))
        }
        let qualityFlags =
            (stabilizesSpatialDetail ? 8 : 0) | (identityLow ? 64 : 0) | (effectiveVTBorderGuard ? 8192 : 0)
            | (recipe.preVTHUDInpaintApplied ? 65536 : 0) | (effectiveExactPhase ? 131072 : 0)
            | effectiveComposeFlags
        var uniforms = HybridPreviewUniforms(
            primary: primaryUniforms,
            split: SIMD4<Float>(
                compare ? 1 : 0, floor(Float(destination.width) * 0.5), ditherScale, 1),
            offsets: SIMD4<Float>(srcA.chromaOffset.x, srcA.chromaOffset.y, srcB.chromaOffset.x, srcB.chromaOffset.y),
            weights: SIMD4<Float>(
                recipe.phase, recipe.restoresStaticPixels ? 1 : 0, effectiveSharpenStrength,
                Float(qualityFlags)),
            post: SIMD4<Float>(rcasStrength, postFlags, 0, 0))
        encoder.setRenderPipelineState(pipeline)
        if recipe.isBGRA {
            encoder.setFragmentTexture(srcA.primary, index: 0)
            encoder.setFragmentTexture(srcB.primary, index: 1)
            encoder.setFragmentTexture(lowA.luma, index: 2)
            encoder.setFragmentTexture(lowA.chroma, index: 3)
            encoder.setFragmentTexture(lowB.luma, index: 4)
            encoder.setFragmentTexture(lowB.chroma, index: 5)
            encoder.setFragmentTexture(lowMid.luma, index: 6)
            encoder.setFragmentTexture(lowMid.chroma, index: 7)
            if useMotion, let detailTex = activeMotionDetailTexture {
                encoder.setFragmentTexture(detailTex, index: 8)
            }
        } else {
            guard let aChroma = srcA.chroma, let bChroma = srcB.chroma else { return false }
            encoder.setFragmentTexture(srcA.primary, index: 0)
            encoder.setFragmentTexture(aChroma, index: 1)
            encoder.setFragmentTexture(srcB.primary, index: 2)
            encoder.setFragmentTexture(bChroma, index: 3)
            encoder.setFragmentTexture(lowA.luma, index: 4)
            encoder.setFragmentTexture(lowA.chroma, index: 5)
            encoder.setFragmentTexture(lowB.luma, index: 6)
            encoder.setFragmentTexture(lowB.chroma, index: 7)
            encoder.setFragmentTexture(lowMid.luma, index: 8)
            encoder.setFragmentTexture(lowMid.chroma, index: 9)
            if useMotion, let detailTex = activeMotionDetailTexture {
                encoder.setFragmentTexture(detailTex, index: 10)
            }
            if useAnchorMap, let anchorTex = activeAnchorMapTexture {
                encoder.setFragmentTexture(anchorTex, index: 11)
            }
        }
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<HybridPreviewUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        retainedViews.append(contentsOf: srcA.views)
        retainedViews.append(contentsOf: srcB.views)
        if !retainedSelectViews {
            retainedViews.append(contentsOf: lowA.views)
            retainedViews.append(contentsOf: lowB.views)
            retainedViews.append(contentsOf: lowMid.views)
            if let motionView { retainedViews.append(motionView) }
            if let forwardMotionView { retainedViews.append(forwardMotionView) }
        }
        return true
    }

    /// Pre-creates preview render and deferred-hybrid compute pipeline states off the display callback,
    /// populating the existing caches so the first presented frame avoids synchronous pipeline compilation.
    func prewarmPipelines(pixelFormats: [MTLPixelFormat] = [.bgr10a2Unorm, .bgra8Unorm]) {
        var seen: Set<UInt> = []
        let hdrBits = UInt32(Self.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ))
        let hasRCAS = (globalRCASOverride ?? Self.globalRCASStrength) > 0.001
        for format in pixelFormats where seen.insert(format.rawValue).inserted {
            _ = try? renderPipeline(for: format, specialization: nil)
            let ditherEnabled = format == .bgra8Unorm || format == .bgr10a2Unorm || format == .rgb10a2Unorm
            let modes: [(hdrMode: UInt32, colorMode: UInt32)]
            switch format {
            case .bgr10a2Unorm, .rgb10a2Unorm:
                modes = [(hdrBits, 0), (0, 1)]
            case .rgba16Float:
                modes = [(hdrBits, 5)]
            default:
                modes = [(0, 1)]
            }
            for mode in modes {
                let pSpec = PreviewSpecialization(
                    windowAA: false, hasRCAS: hasRCAS, hdrMode: mode.hdrMode, colorMode: mode.colorMode,
                    primaryIsNV12: true, hdr10Deband: true, ditherEnabled: ditherEnabled,
                    chromaJBU: Self.chromaJBUEnabled, tpdfDither: resolvedTPDFDither,
                    hdr10SmoothToe: resolvedHDR10SmoothToe)
                _ = try? renderPipeline(for: format, specialization: pSpec)
                for borderGuard in [false, true] {
                    if resolvedHybridShaderSpec {
                        let baseExt = ExtendedHybridSpecialization(
                            preVTApplied: false, exactPhase: false, hasCAS: true,
                            rcasHDRTextGuard: resolvedRCASHDRTextGuard)
                        let preVTExt = ExtendedHybridSpecialization(
                            preVTApplied: true, exactPhase: false, hasCAS: true,
                            rcasHDRTextGuard: resolvedRCASHDRTextGuard)
                        let hSpec = HybridSpecialization(
                            compare: false, windowAA: false, hasRCAS: hasRCAS, hdrMode: mode.hdrMode,
                            colorMode: mode.colorMode, hdr10Deband: true, ditherEnabled: ditherEnabled,
                            spatialMovingDetail: false, identityLow: false,
                            vtBorderGuard: borderGuard, sameMotionLowSize: true,
                            chromaJBU: Self.chromaJBUEnabled, tpdfDither: resolvedTPDFDither,
                            hdr10SmoothToe: resolvedHDR10SmoothToe, extended: baseExt)
                        let hSpecPreVT = HybridSpecialization(
                            compare: false, windowAA: false, hasRCAS: hasRCAS, hdrMode: mode.hdrMode,
                            colorMode: mode.colorMode, hdr10Deband: true, ditherEnabled: ditherEnabled,
                            spatialMovingDetail: false, identityLow: false,
                            vtBorderGuard: borderGuard, sameMotionLowSize: true,
                            chromaJBU: Self.chromaJBUEnabled, tpdfDither: resolvedTPDFDither,
                            hdr10SmoothToe: resolvedHDR10SmoothToe, extended: preVTExt)
                        _ = try? hybridRenderPipeline(for: format, hasMotion: true, specialization: hSpec)
                        _ = try? hybridRenderPipeline(
                            for: format, hasMotion: true, hasAnchorMap: true, specialization: hSpec)
                        _ = try? hybridRenderPipeline(
                            for: format, hasMotion: true, hasAnchorMap: true, specialization: hSpecPreVT)
                        if resolvedTrimPrewarmPSO && format == .bgr10a2Unorm && mode.hdrMode == hdrBits
                            && !borderGuard
                        {
                            let fast720Spec = HybridSpecialization(
                                compare: false, windowAA: false, hasRCAS: hasRCAS, hdrMode: mode.hdrMode,
                                colorMode: mode.colorMode, hdr10Deband: true, ditherEnabled: ditherEnabled,
                                spatialMovingDetail: false, identityLow: false,
                                vtBorderGuard: false, sameMotionLowSize: false,
                                chromaJBU: Self.chromaJBUEnabled, tpdfDither: resolvedTPDFDither,
                                hdr10SmoothToe: resolvedHDR10SmoothToe, extended: preVTExt)
                            _ = try? hybridRenderPipeline(
                                for: format, hasMotion: true, hasAnchorMap: true, specialization: fast720Spec)
                        }
                    } else {
                        let hSpec = HybridSpecialization(
                            compare: false, windowAA: false, hasRCAS: hasRCAS, hdrMode: mode.hdrMode,
                            colorMode: mode.colorMode, hdr10Deband: true, ditherEnabled: ditherEnabled,
                            spatialMovingDetail: false, identityLow: false,
                            vtBorderGuard: borderGuard, sameMotionLowSize: true,
                            chromaJBU: Self.chromaJBUEnabled, tpdfDither: resolvedTPDFDither,
                            hdr10SmoothToe: resolvedHDR10SmoothToe, extended: nil)
                        _ = try? hybridRenderPipeline(for: format, hasMotion: true, specialization: hSpec)
                        _ = try? hybridRenderPipeline(
                            for: format, hasMotion: true, hasAnchorMap: true, specialization: hSpec)
                    }
                }
            }
        }
        if !resolvedTrimPrewarmPSO {
            for hasForward in [false, true] {
                for sampleMid in [false, true] {
                    _ = try? selectMotionPipeline(hasForwardMotion: hasForward, sampleMid: sampleMid)
                }
            }
        }
    }

    private func selectMotionPipeline(hasForwardMotion: Bool, sampleMid: Bool) throws -> (any MTLComputePipelineState)?
    {
        let key = SelectMotionKey(hasForwardMotion: hasForwardMotion, sampleMid: sampleMid)
        if let existing = selectMotionPipelines[key] { return existing }
        guard let renderLibrary else { return nil }
        let constants = MTLFunctionConstantValues()
        var hasMotion = true
        var hasFwd = hasForwardMotion
        var sampleMidFlag = sampleMid
        constants.setConstantValue(&hasMotion, type: .bool, index: 0)
        constants.setConstantValue(&hasFwd, type: .bool, index: 1)
        constants.setConstantValue(&sampleMidFlag, type: .bool, index: 2)
        var chromaticRescue = HybridInterpolator.chromaticRescueEnabled
        constants.setConstantValue(&chromaticRescue, type: .bool, index: 29)
        let function = try renderLibrary.makeFunction(name: "previewSelectMotion", constantValues: constants)
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        let pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        selectMotionPipelines[key] = pipeline
        pipelineCreations += 1
        return pipeline
    }

    private static func populatePreviewConstants(
        _ constants: MTLFunctionConstantValues,
        useSpec: Bool, compare: Bool, windowAA: Bool, hasRCAS: Bool,
        hdrMode: UInt32, colorMode: UInt32, primaryIsNV12: Bool,
        hdr10Deband: Bool, ditherEnabled: Bool, chromaJBU: Bool,
        tpdfDither: Bool, hdr10SmoothToe: Bool
    ) {
        var cUseSpec = useSpec
        var cCompare = compare
        var cWindowAA = windowAA
        var cHasRCAS = hasRCAS
        var cHDRMode = hdrMode
        var cColorMode = colorMode
        var cPrimaryIsNV12 = primaryIsNV12
        var cHDR10Deband = hdr10Deband
        var cDitherEnabled = ditherEnabled
        var cChromaJBU = chromaJBU
        var cTPDFDither = tpdfDither
        var cSmoothEnhanced = hdr10SmoothToe
        constants.setConstantValue(&cUseSpec, type: .bool, index: 3)
        constants.setConstantValue(&cCompare, type: .bool, index: 4)
        constants.setConstantValue(&cWindowAA, type: .bool, index: 5)
        constants.setConstantValue(&cHasRCAS, type: .bool, index: 6)
        constants.setConstantValue(&cHDRMode, type: .uint, index: 7)
        constants.setConstantValue(&cColorMode, type: .uint, index: 8)
        constants.setConstantValue(&cPrimaryIsNV12, type: .bool, index: 9)
        constants.setConstantValue(&cHDR10Deband, type: .bool, index: 11)
        constants.setConstantValue(&cDitherEnabled, type: .bool, index: 14)
        constants.setConstantValue(&cChromaJBU, type: .bool, index: 30)
        constants.setConstantValue(&cTPDFDither, type: .bool, index: 36)
        constants.setConstantValue(&cSmoothEnhanced, type: .bool, index: 37)
    }

    private func hybridRenderPipeline(
        for pixelFormat: MTLPixelFormat, hasMotion: Bool, hasAnchorMap: Bool = false, isBGRA: Bool = false,
        specialization: HybridSpecialization? = nil
    ) throws -> (
        any MTLRenderPipelineState
    )? {
        let resolvedMotion = hasMotion
        let resolvedAnchorMap = !isBGRA && resolvedMotion && hasAnchorMap
        let resolvedSpec = (isBGRA && !resolvedBGRAHybridParity) ? nil : specialization
        let key = HybridPipelineKey(
            format: pixelFormat.rawValue, hasMotion: resolvedMotion, hasAnchorMap: resolvedAnchorMap, isBGRA: isBGRA,
            specialization: resolvedSpec)
        if let existing = hybridRenderPipelines[key] { return existing }
        guard let renderLibrary,
            let vertex = renderLibrary.makeFunction(name: "previewVertex")
        else { return nil }
        let constants = MTLFunctionConstantValues()
        var motion = resolvedMotion
        var fwd = false
        var sampleMid = false
        constants.setConstantValue(&motion, type: .bool, index: 0)
        constants.setConstantValue(&fwd, type: .bool, index: 1)
        constants.setConstantValue(&sampleMid, type: .bool, index: 2)
        let s = resolvedSpec
        Self.populatePreviewConstants(
            constants,
            useSpec: s != nil,
            compare: s?.compare ?? false,
            windowAA: s?.windowAA ?? false,
            hasRCAS: s?.hasRCAS ?? false,
            hdrMode: s?.hdrMode ?? 0,
            colorMode: s?.colorMode ?? 0,
            primaryIsNV12: !isBGRA,
            hdr10Deband: s?.hdr10Deband ?? false,
            ditherEnabled: s?.ditherEnabled ?? false,
            chromaJBU: s?.chromaJBU ?? false,
            tpdfDither: s?.tpdfDither ?? false,
            hdr10SmoothToe: s?.hdr10SmoothToe ?? false)
        var cSpatial = s?.spatialMovingDetail ?? false
        var cIdentityLow = s?.identityLow ?? false
        var cVTBorderGuard = s?.vtBorderGuard ?? false
        var cSameMotionLowSize = s?.sameMotionLowSize ?? false
        var cHasAnchorMap = resolvedAnchorMap
        constants.setConstantValue(&cSpatial, type: .bool, index: 18)
        constants.setConstantValue(&cIdentityLow, type: .bool, index: 21)
        constants.setConstantValue(&cVTBorderGuard, type: .bool, index: 26)
        constants.setConstantValue(&cSameMotionLowSize, type: .bool, index: 27)
        constants.setConstantValue(&cHasAnchorMap, type: .bool, index: 28)
        var cUseExtSpec = s?.extended != nil
        var cPreVTApplied = s?.extended?.preVTApplied ?? false
        var cExactPhase = s?.extended?.exactPhase ?? false
        var cHasCAS = s?.extended?.hasCAS ?? false
        var cRCASHDRTextGuard = s?.extended?.rcasHDRTextGuard ?? false
        constants.setConstantValue(&cUseExtSpec, type: .bool, index: 31)
        constants.setConstantValue(&cPreVTApplied, type: .bool, index: 32)
        constants.setConstantValue(&cExactPhase, type: .bool, index: 33)
        constants.setConstantValue(&cHasCAS, type: .bool, index: 34)
        constants.setConstantValue(&cRCASHDRTextGuard, type: .bool, index: 35)
        let fragmentName = isBGRA ? "previewHybridBGRAFragment" : "previewHybridFragment"
        let fragment = try renderLibrary.makeFunction(name: fragmentName, constantValues: constants)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.colorAttachments[0].pixelFormat = pixelFormat
        let pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        hybridRenderPipelines[key] = pipeline
        pipelineCreations += 1
        return pipeline
    }

    private func renderPipeline(
        for pixelFormat: MTLPixelFormat, specialization: PreviewSpecialization? = nil
    ) throws -> (any MTLRenderPipelineState)? {
        let key = PreviewPipelineKey(format: pixelFormat.rawValue, specialization: specialization)
        if let existing = renderPipelines[key] { return existing }
        guard let renderLibrary,
            let vertex = renderLibrary.makeFunction(name: "previewVertex")
        else { return nil }
        let constants = MTLFunctionConstantValues()
        let s = specialization
        Self.populatePreviewConstants(
            constants,
            useSpec: s != nil,
            compare: false,
            windowAA: s?.windowAA ?? false,
            hasRCAS: s?.hasRCAS ?? false,
            hdrMode: s?.hdrMode ?? 0,
            colorMode: s?.colorMode ?? 0,
            primaryIsNV12: s?.primaryIsNV12 ?? false,
            hdr10Deband: s?.hdr10Deband ?? false,
            ditherEnabled: s?.ditherEnabled ?? false,
            chromaJBU: s?.chromaJBU ?? false,
            tpdfDither: s?.tpdfDither ?? false,
            hdr10SmoothToe: s?.hdr10SmoothToe ?? false)
        let fragment = try renderLibrary.makeFunction(name: "previewFragment", constantValues: constants)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.colorAttachments[0].pixelFormat = pixelFormat
        let pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        renderPipelines[key] = pipeline
        pipelineCreations += 1
        return pipeline
    }

    private func makeIntermediateTexture(size: VideoSize, format: MTLPixelFormat) -> (any MTLTexture)? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: size.width, height: size.height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead, .shaderWrite]
        return device.makeTexture(descriptor: descriptor)
    }

    private func encodeOriginal(
        _ frame: PresentationFrame, bounds: CGRect, left: CGRect, colorSpace: CGColorSpace, isHDR10PQ: Bool,
        to target: any MTLTexture, command: any MTLCommandBuffer
    ) throws {
        guard left.width > 0 else { return }
        let original = frame.original
        let size = VideoSize(width: target.width, height: target.height)
        let next = OriginalKey(
            generation: frame.generation, sequence: original.sequence,
            buffer: original.pixelBuffer.withUnsafeBuffer { ObjectIdentifier($0) }, content: original.contentRect,
            canvas: size, format: target.pixelFormat.rawValue, isHDR10PQ: isHDR10PQ)
        let reusable =
            originalWriter.map {
                $0.status == .committed || $0.status == .scheduled || $0.status == .completed
            } ?? false
        if caching, originalKey == next, reusable, let originalTexture {
            try copy(originalTexture, to: target, command: command)
            originalCacheHits += 1
            return
        }
        originalKey = nil
        originalWriter = nil
        if caching, size.pixels <= InputPreset.uhd4K.size.pixels {
            if originalTexture?.width != Int(left.width) || originalTexture?.height != size.height
                || originalTexture?.pixelFormat != target.pixelFormat
            {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: target.pixelFormat, width: Int(left.width), height: size.height, mipmapped: false)
                descriptor.storageMode = .private
                descriptor.usage = [.renderTarget, .shaderRead, .shaderWrite]
                originalTexture = device.makeTexture(descriptor: descriptor)
            }
        } else {
            originalTexture = nil
        }
        let image = original.pixelBuffer.withUnsafeBuffer { CIImage(cvPixelBuffer: $0) }
        let fitted = fittedPreviewImage(
            image, inputSize: original.size, contentRect: original.contentRect, bounds: bounds)
        try render(
            fitted, region: left, to: originalTexture ?? target, at: .zero, colorSpace: colorSpace, command: command)
        if let originalTexture {
            try copy(originalTexture, to: target, command: command)
            originalKey = next
            originalWriter = command
        }
        originalRenders += 1
    }

    private func render(
        _ image: CIImage, region: CGRect, to target: any MTLTexture, at point: CGPoint,
        colorSpace: CGColorSpace = PixelConverter.sRGB, command: any MTLCommandBuffer
    ) throws {
        guard !region.isEmpty else { return }
        let destination = CIRenderDestination(mtlTexture: target, commandBuffer: command)
        destination.colorSpace = colorSpace
        // Store the image's upper row at Metal row zero, for private and drawable textures alike.
        destination.isFlipped = true
        _ = try context.startTask(toRender: image, from: region, to: destination, at: point)
    }

    private func copy(_ source: any MTLTexture, to destination: any MTLTexture, command: any MTLCommandBuffer) throws {
        guard let blit = command.makeBlitCommandEncoder() else {
            throw PipelineError(AppText("无法提交预览缓存", "Could not submit the preview cache."))
        }
        blit.copy(
            from: source, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: source.width, height: source.height, depth: 1),
            to: destination, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
    }
}
