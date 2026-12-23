import CoreMedia
import CoreVideo
import Foundation
import Metal
import VideoToolbox

extension HybridInterpolator {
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
            let poolCapacity = Self.motionDetailPoolCapacity(
                multiplier: multiplier, highRefreshPacing: highRefreshPacingEnabled,
                sixtyToOneTwenty: sixtyToOneTwentyEnabled, highRefreshSizing: highRefreshSizingEnabled)
            motionDetailPool = MotionDetailSlotPool(
                device: device, selectSize: selectSize, capacity: poolCapacity)
        }
        guard let pool = motionDetailPool else { return nil }
        guard let lowA = try? planes(selectPrevBuffer, size: activeSelectLow),
            let lowB = try? planes(selectCurrBuffer, size: activeSelectLow),
            let lowMid = try? planes(midpoint, size: activeLow)
        else { return nil }
        var fullAView: CVMetalTexture?
        var fullBView: CVMetalTexture?
        let sampledMid = selectSize != activeLow
        previousFull?.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange else {
                return
            }
            fullAView = try? texture(pixel, format: .r8Unorm, size: input, plane: 0)
        }
        currentFull?.withUnsafeBuffer { pixel in
            guard CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange else {
                return
            }
            fullBView = try? texture(pixel, format: .r8Unorm, size: input, plane: 0)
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
        let wantsAnchorMap = Self.supportsAnchorMap(
            activeSelectLow: activeSelectLow, selectSize: selectSize,
            motionGridSize: VideoSize(width: motionTexture.width, height: motionTexture.height),
            hdEnabled: adaptiveScaleHDEnabled)
        guard
            let token = pool.acquire(
                hasForward: forwardMotionTexture != nil, wantsAnchorMap: wantsAnchorMap,
                anchorChromaContrast: true)
        else { return nil }
        guard let command = queue.makeCommandBuffer(), let select = command.makeComputeCommandEncoder() else {
            return nil
        }
        lastPrecomputedHDRModeBits = hdrBits
        let exactPhase = Self.needsExactPhaseCorrection(
            phase: phase, enabled: tripleExactPhaseOverride ?? Self.tripleExactPhaseEnabled)
        let motionFlags =
            hdrBits | (preVTHUDInpaintApplied ? 32768 : 0) | (exactPhase ? 131072 : 0)
            | effectiveSelectMotionFeatureFlags
        var weights = SIMD4<Float>(
            phase, restoresStaticPixels ? 1 : 0, sharpenStrength ?? detailMode.sharpenStrength,
            Float(motionSize.width))
        var motionParams = SIMD4<Float>(
            1 / Float(motionSize.width), 1 / Float(motionSize.height),
            Float(motionSize.width) / Float(forwardMotionSize.width),
            Float(motionFlags))
        guard
            let selectRetained = try? encodeSelectMotionPass(
                encoder: select,
                lowA: (lowA.luma, lowA.chroma), lowB: (lowB.luma, lowB.chroma),
                lowMidLuma: lowMid.luma, lowMidChroma: lowMid.chroma, motionTexture: motionTexture,
                forwardMotionTexture: forwardMotionTexture,
                fullALuma: fullATexture, fullBLuma: fullBTexture, detailOut: token.texture,
                activeSelectLow: activeSelectLow, sampledMid: sampledMid,
                motionFlags: motionFlags, anchorTarget: token.anchorTexture,
                preVTHUDInpaintApplied: preVTHUDInpaintApplied,
                selectPairIDs: (ObjectIdentifier(selectPrevBuffer), ObjectIdentifier(selectCurrBuffer)),
                weights: &weights, motionParams: &motionParams)
        else {
            select.endEncoding()
            return nil
        }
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
        let submittedAt = mediaHostTime()
        let latencyTracker = precomputeLatencyTracker
        command.addCompletedHandler { _ in
            latencyTracker.record(seconds: mediaHostTime() - submittedAt)
            withExtendedLifetime(retained) {}
        }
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
        precomputeMotionDetail: Bool = true,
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
        } else {
            let prevBGRA = isDirectBGRA(previous.pixelBuffer)
            let currBGRA = isDirectBGRA(current.pixelBuffer)
            guard prevBGRA.valid, currBGRA.valid, prevBGRA.hdr10 == currBGRA.hdr10,
                prevBGRA.needsRec709 == currBGRA.needsRec709
            else { return nil }
            recipeHDR10 = prevBGRA.hdr10
            recipeIsBGRA = true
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
        let allowMotion = !recipeIsBGRA || windowMotionEstimationEnabled
        let precomputed: PrecomputedMotionDetail?
        if precomputeMotionDetail, allowMotion, let motionField {
            precomputed = self.precomputeMotionDetail(
                previousLow: previousLow, currentLow: currentLow, midpoint: midpoint,
                phase: phase, motionField: motionField, isHDR10PQ: recipeHDR10,
                sharpenStrength: sharpenStrength, lowSize: activeLow,
                selectPreviousLow: resolvedSelectPrev, selectCurrentLow: resolvedSelectCurr,
                selectLowSize: resolvedSelectLowSize,
                previousFull: recipeIsBGRA ? nil : previous.pixelBuffer,
                currentFull: recipeIsBGRA ? nil : current.pixelBuffer,
                preVTHUDInpaintApplied: preVTHUDInpaintApplied)
        } else {
            precomputed = nil
        }
        let exactPhase = Self.needsExactPhaseCorrection(
            phase: phase, enabled: tripleExactPhaseOverride ?? Self.tripleExactPhaseEnabled)
        return HybridPreviewRecipe(
            previous: previous.pixelBuffer, current: current.pixelBuffer,
            previousLow: previousLow, currentLow: currentLow, midpoint: midpoint,
            motionBackward: allowMotion ? motionField?.backward : nil,
            motionForward: allowMotion ? motionField?.forward : nil,
            phase: phase, sharpenStrength: sharpenStrength ?? detailMode.sharpenStrength,
            restoresStaticPixels: restoresStaticPixels,
            inputSize: input, lowSize: activeLow, motionSize: motionSize, forwardMotionSize: forwardMotionSize,
            selectSize: selectSize, isHDR10PQ: recipeHDR10, isBGRA: recipeIsBGRA,
            precomputedMotionDetail: precomputed,
            selectPreviousLow: resolvedSelectPrev, selectCurrentLow: resolvedSelectCurr,
            selectLowSize: resolvedSelectLowSize, preVTHUDInpaintApplied: preVTHUDInpaintApplied,
            exactPhaseCorrection: exactPhase)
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
                first.chroma != nil && second.chroma != nil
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
                let sampledMid = selectSize != activeLow
                let identityLow = input == activeLow
                let resolvedReferencePQ =
                    hdr10ReferencePQOverride ?? PreviewImageRenderer.hdr10ReferencePQEnabled
                let hdrBits =
                    isHDR10
                    ? PreviewImageRenderer.hdr10ShaderModeBits(referencePQ: resolvedReferencePQ) : 0
                let exactPhase = Self.needsExactPhaseCorrection(
                    phase: phase, enabled: tripleExactPhaseOverride ?? Self.tripleExactPhaseEnabled)
                let motionFlags =
                    hdrBits | (preVTHUDInpaintApplied ? 32768 : 0) | (exactPhase ? 131072 : 0)
                    | effectiveSelectMotionFeatureFlags
                let composeFlags =
                    hdrBits | (stabilizesSpatialDetail ? 8 : 0) | (identityLow ? 64 : 0)
                    | (exactPhase ? 131072 : 0) | effectiveComposeFeatureFlags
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
                    selectRetained = try encodeSelectMotionPass(
                        encoder: select,
                        lowA: (selectLowA.luma, selectLowA.chroma), lowB: (selectLowB.luma, selectLowB.chroma),
                        lowMidLuma: lowMid.luma, lowMidChroma: lowMid.chroma, motionTexture: motionTexture,
                        forwardMotionTexture: forwardMotionTexture,
                        fullALuma: first.chroma != nil ? first.image : selectLowA.luma,
                        fullBLuma: second.chroma != nil ? second.image : selectLowB.luma,
                        detailOut: motionDetail,
                        activeSelectLow: selectLowSize ?? activeLow, sampledMid: sampledMid,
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

    struct Source {
        let image: any MTLTexture
        let chroma: (any MTLTexture)?
        let offset: SIMD2<Float>
        let views: [CVMetalTexture]
    }

    struct Planes {
        let luma: any MTLTexture
        let chroma: any MTLTexture
        let views: [CVMetalTexture]
    }

    func reference(_ frame: VideoFrame) throws -> Source? {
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

    func planes(_ buffer: CVReadOnlyPixelBuffer, size: VideoSize) throws -> Planes {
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

    func texture(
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

    func flushTextureCacheIfDue() {
        textureCacheFlushCounter &+= 1
        if textureCacheFlushCounter >= 60 {
            textureCacheFlushCounter = 0
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    /// Halves a 420v Rec.709 surface on the CPU using SIMD halving adds (ARM64 urhadd/uhadd), matching
    /// `shrinkLuma`/`shrinkChroma` across all six supported chroma sitings without a GPU round trip.
}
