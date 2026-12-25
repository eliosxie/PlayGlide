import CoreVideo
import Foundation
import Metal

extension HybridInterpolator {
    func resolveHUDPersistTextures() -> (read: any MTLTexture, write: any MTLTexture)? {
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
            let opqZoneFinal = makePriv(.r8Unorm, zw, zh),
            let gradZoneRaw = makePriv(.rgba8Unorm, zw, zh),
            let maskRaw = makePriv(.r8Unorm, target.width, target.height),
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
            size: target, opqZoneRaw: opqZoneRaw, opqZoneSeed: opqZoneSeed,
            opqZoneFinal: opqZoneFinal, gradZoneRaw: gradZoneRaw,
            maskRaw: maskRaw, maskDil: maskDil,
            pyrA: pA, pyrB: pB, pushA: uA, pushB: uB)
        hudInpaintPyramids[target] = created
        return created
    }

    private func resolveCleanSourcePool(for target: VideoSize) -> PixelBufferPool? {
        if target == fastFlowScaleSize {
            if let existing = fastCleanSourcePool { return existing }
            guard supportsAdaptiveFlowScale else { return nil }
            let created = try? PixelBufferPool(
                size: fastFlowScaleSize, format: sourceFormat, requirements: fastSourceRequirements)
            fastCleanSourcePool = created
            return created
        }
        if target == low {
            if let existing = lowCleanSourcePool { return existing }
            let created = try? PixelBufferPool(size: low, format: sourceFormat, requirements: sourceRequirements)
            lowCleanSourcePool = created
            return created
        }
        return nil
    }

    struct BatchedFullLowPairResult {
        let previousLow1080: CVReadOnlyPixelBuffer
        let currentLow1080: CVReadOnlyPixelBuffer
        let vtPrevious: CVReadOnlyPixelBuffer
        let vtCurrent: CVReadOnlyPixelBuffer
        let preVTHUDInpaintApplied: Bool
        let commandBufferCount: Int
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

        var maskRadius = min(max(dilateRadius, 0), 3)
        encoder.setComputePipelineState(pipelines.dilateMask2DSparseTG)
        encoder.setTexture(pyramid.maskRaw, index: 0)
        encoder.setTexture(pyramid.opqZoneFinal, index: 1)
        encoder.setTexture(pyramid.maskDil, index: 2)
        encoder.setTexture(lowALuma, index: 3)
        encoder.setTexture(lowAChroma, index: 4)
        encoder.setTexture(lowBLuma, index: 5)
        encoder.setTexture(lowBChroma, index: 6)
        encoder.setBytes(&maskRadius, length: MemoryLayout<Int32>.stride, index: 0)
        encoder.dispatchThreadgroups(fullGroups, threadsPerThreadgroup: tg)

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

        encoder.setComputePipelineState(
            isPreVTTentPullEnabled ? pipelines.pullPushDownPairTent : pipelines.pullPushDownPair)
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

    /// Single-command-buffer Pre-VT preparation for fast-pan (`720p`) pairs (always enabled by default;
    /// `isPreVTBatchCommandEnabled` remains available as a test override): batches uncached `4K -> 1056p` shrink (when `existing*Low` are nil and GPU
    /// shrink applies), uncached `1056p -> 720p` shrink, and HUD Pull-Push inpainting into one serial
    /// `MTLCommandBuffer` and one `waitUntilCompleted()`. Publishes caches only after GPU completion and returns nil
    /// on any fallback path.
    func prepareFastLowPairBatched(
        previous: VideoFrame, current: VideoFrame,
        existingPreviousLow: CVReadOnlyPixelBuffer? = nil,
        existingCurrentLow: CVReadOnlyPixelBuffer? = nil,
        allowPreVTHUDInpaint: Bool = true
    ) -> BatchedFastLowPairResult? {
        guard isPreVTBatchCommandEnabled, let fastSourcePool else { return nil }
        let fastTarget = fastFlowScaleSize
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
            allowPreVTHUDInpaint
            && (preVTHUDInpaintOverride ?? Self.preVTHUDInpaintEnabled)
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
            func resolveDirectFastSource(
                _ frame: VideoFrame, existing: (source: Source, chroma: any MTLTexture)?
            ) -> (source: Source, chroma: any MTLTexture)? {
                guard isDirectFastShrinkEnabled && input != low else { return nil }
                if let existing { return existing }
                guard let src = try? reference(frame), let chroma = src.chroma else { return nil }
                retained.append(src)
                return (src, chroma)
            }
            if needsFastPrevShrink {
                let directPrev = resolveDirectFastSource(previous, existing: lowPrevSource)
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(directPrev?.source.image ?? lowPrevTex.luma, index: 0)
                encoder.setTexture(fastPrevTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: fastTarget.width, height: fastTarget.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(directPrev?.chroma ?? lowPrevTex.chroma, index: 0)
                encoder.setTexture(fastPrevTex.chroma, index: 1)
                var fastPrevOffset = directPrev?.source.offset ?? fastLowChromaOffset(for: previous)
                encoder.setBytes(&fastPrevOffset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: fastHalf.width, height: fastHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if needsFastCurrShrink {
                let directCurr = resolveDirectFastSource(current, existing: lowCurrSource)
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(directCurr?.source.image ?? lowCurrTex.luma, index: 0)
                encoder.setTexture(fastCurrTex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: fastTarget.width, height: fastTarget.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(directCurr?.chroma ?? lowCurrTex.chroma, index: 0)
                encoder.setTexture(fastCurrTex.chroma, index: 1)
                var fastCurrOffset = directCurr?.source.offset ?? fastLowChromaOffset(for: current)
                encoder.setBytes(&fastCurrOffset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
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
            Self.storeTwoSlotCache(&cachedLow, source: previous.pixelBuffer, low: ro)
            finalLowPrev = ro
        } else if let readyLowPrev {
            if existingPreviousLow == nil && !cachedLow.contains(where: { $0.source === previous.pixelBuffer }) {
                Self.storeTwoSlotCache(&cachedLow, source: previous.pixelBuffer, low: readyLowPrev)
            }
            finalLowPrev = readyLowPrev
        } else {
            return nil
        }

        let finalLowCurr: CVReadOnlyPixelBuffer
        if let mut = mutLowCurr?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            Self.storeTwoSlotCache(&cachedLow, source: current.pixelBuffer, low: ro)
            finalLowCurr = ro
        } else if let readyLowCurr {
            if existingCurrentLow == nil && !cachedLow.contains(where: { $0.source === current.pixelBuffer }) {
                Self.storeTwoSlotCache(&cachedLow, source: current.pixelBuffer, low: readyLowCurr)
            }
            finalLowCurr = readyLowCurr
        } else {
            return nil
        }

        let finalFastPrev: CVReadOnlyPixelBuffer
        if let mut = mutFastPrev?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            Self.storeTwoSlotCache(&cachedFastLow, source: previous.pixelBuffer, low: ro)
            finalFastPrev = ro
        } else if let readyFastPrev {
            finalFastPrev = readyFastPrev
        } else {
            return nil
        }

        let finalFastCurr: CVReadOnlyPixelBuffer
        if let mut = mutFastCurr?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            Self.storeTwoSlotCache(&cachedFastLow, source: current.pixelBuffer, low: ro)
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

    /// Single-command-buffer Pre-VT preparation for full-scale (`1056p`/`1080p`) panning pairs
    /// (`PLAYGLIDE_PREVT_FULL_BATCH=0` opts out): batches uncached `4K -> 1056p` GPU shrink and
    /// 19-dispatch Pull-Push HUD inpainting into one serial `MTLCommandBuffer` + one `waitUntilCompleted()`.
    /// Uses identical kernels, cache publishing, and `lastPreVTCleanPair` semantics as `lowFrame` + `inpaintLowPair`.
    func prepareFullLowPairBatched(
        previous: VideoFrame, current: VideoFrame,
        allowPreVTHUDInpaint: Bool = true
    ) -> BatchedFullLowPairResult? {
        guard isPreVTFullBatchEnabled, isPreVTBatchCommandEnabled else { return nil }
        let canBatchGPUPrimaryLow =
            input != low && motionSourcePool == nil
            && !(usesCPUDownscale && input.width == low.width * 2 && input.height == low.height * 2)
        guard canBatchGPUPrimaryLow else { return nil }
        let lowHalf = VideoSize(width: low.width / 2, height: low.height / 2)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        var retained: [Any] = []

        func resolveLow(_ frame: VideoFrame) -> (
            ready: CVReadOnlyPixelBuffer?, mutable: ExclusiveMutableBuffer?,
            tex: (luma: any MTLTexture, chroma: any MTLTexture),
            gpuSrc: (source: Source, chroma: any MTLTexture)?,
            cacheHit: Bool, cacheMiss: Bool
        )? {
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
            guard let source = try? reference(frame), let chroma = source.chroma,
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

        guard let lowP = resolveLow(previous), let lowC = resolveLow(current) else { return nil }
        let activeMinAge = hudPersistMinAgeOverride ?? Self.hudPersistMinAge
        let dilateRadius: Int32 = low.width <= Self.pan864pAdaptiveFlowScaleSize.width ? 2 : 3
        var mutCleanPrev: ExclusiveMutableBuffer?
        var mutCleanCurr: ExclusiveMutableBuffer?
        var cleanTex: (ay: any MTLTexture, ac: any MTLTexture, by: any MTLTexture, bc: any MTLTexture)?
        var activePyramid: HUDInpaintPyramid?
        var activePersistTex: (any MTLTexture)?
        let wantsInpaint =
            allowPreVTHUDInpaint
            && (preVTHUDInpaintOverride ?? Self.preVTHUDInpaintEnabled)
            && hudPersistMovingFrames >= Int(activeMinAge)
            && !hudPersistNeedsClear
            && hudPersistTextures.count == 2
        if wantsInpaint,
            let cleanPool = resolveCleanSourcePool(for: low),
            let pyramid = resolveHUDInpaintPyramid(for: low),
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
                    if let cAYView = try? texture(destA, format: .r8Unorm, size: low, usage: .shaderWrite),
                        let cACView = try? texture(
                            destA, format: .rg8Unorm, size: lowHalf, plane: 1, usage: .shaderWrite),
                        let cBYView = try? texture(destB, format: .r8Unorm, size: low, usage: .shaderWrite),
                        let cBCView = try? texture(
                            destB, format: .rg8Unorm, size: lowHalf, plane: 1, usage: .shaderWrite),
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

        let didPrimaryLow = lowP.gpuSrc != nil || lowC.gpuSrc != nil
        let didInpaint = cleanTex != nil && activePyramid != nil && activePersistTex != nil
        var commandBufferCount = 0
        if didPrimaryLow || didInpaint {
            guard let command = queue.makeCommandBuffer(),
                let encoder = command.makeComputeCommandEncoder()
            else { return nil }
            if let lowPrevSource = lowP.gpuSrc {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowPrevSource.source.image, index: 0)
                encoder.setTexture(lowP.tex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowPrevSource.chroma, index: 0)
                encoder.setTexture(lowP.tex.chroma, index: 1)
                var offset = lowPrevSource.source.offset
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: lowHalf.width, height: lowHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if let lowCurrSource = lowC.gpuSrc {
                encoder.setComputePipelineState(shrinkLuma)
                encoder.setTexture(lowCurrSource.source.image, index: 0)
                encoder.setTexture(lowC.tex.luma, index: 1)
                encoder.dispatchThreads(
                    MTLSize(width: low.width, height: low.height, depth: 1), threadsPerThreadgroup: tg)
                encoder.setComputePipelineState(shrinkChroma)
                encoder.setTexture(lowCurrSource.chroma, index: 0)
                encoder.setTexture(lowC.tex.chroma, index: 1)
                var offset = lowCurrSource.source.offset
                encoder.setBytes(&offset, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: lowHalf.width, height: lowHalf.height, depth: 1), threadsPerThreadgroup: tg)
            }
            if let cleanTex, let activePyramid, let activePersistTex {
                encodeHUDInpaintPair(
                    into: encoder, persistTex: activePersistTex,
                    lowALuma: lowP.tex.luma, lowAChroma: lowP.tex.chroma,
                    lowBLuma: lowC.tex.luma, lowBChroma: lowC.tex.chroma,
                    refALuma: lowP.tex.luma, refAChroma: lowP.tex.chroma,
                    refBLuma: lowC.tex.luma, refBChroma: lowC.tex.chroma,
                    target: low, pyramid: activePyramid,
                    minAge: activeMinAge, dilateRadius: dilateRadius,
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
            if didInpaint {
                pendingInpaintGPUWait += waitDuration
                pendingInpaintGPUExecution += execDuration
            } else {
                pendingLowGPUWait += waitDuration
                pendingLowGPUExecution += execDuration
            }
            flushTextureCacheIfDue()
            guard command.status == .completed else { return nil }
            commandBufferCount = 1
        }

        if lowP.cacheHit { pendingLowCacheHits += 1 }
        if lowP.cacheMiss { pendingLowCacheMisses += 1 }
        if lowC.cacheHit { pendingLowCacheHits += 1 }
        if lowC.cacheMiss { pendingLowCacheMisses += 1 }
        let finalLowPrev: CVReadOnlyPixelBuffer
        if let mut = lowP.mutable?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            Self.storeTwoSlotCache(&cachedLow, source: previous.pixelBuffer, low: ro)
            finalLowPrev = ro
        } else if let readyLowPrev = lowP.ready {
            if !cachedLow.contains(where: { $0.source === previous.pixelBuffer }) {
                Self.storeTwoSlotCache(&cachedLow, source: previous.pixelBuffer, low: readyLowPrev)
            }
            finalLowPrev = readyLowPrev
        } else {
            return nil
        }

        let finalLowCurr: CVReadOnlyPixelBuffer
        if let mut = lowC.mutable?.take() {
            let ro = CVReadOnlyPixelBuffer(mut)
            Self.storeTwoSlotCache(&cachedLow, source: current.pixelBuffer, low: ro)
            finalLowCurr = ro
        } else if let readyLowCurr = lowC.ready {
            if !cachedLow.contains(where: { $0.source === current.pixelBuffer }) {
                Self.storeTwoSlotCache(&cachedLow, source: current.pixelBuffer, low: readyLowCurr)
            }
            finalLowCurr = readyLowCurr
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
                dilatedMask: activePyramid.maskDil, size: low)
            vtPrev = roA
            vtCurr = roB
            inpaintApplied = true
        } else {
            vtPrev = finalLowPrev
            vtCurr = finalLowCurr
            inpaintApplied = false
        }

        return BatchedFullLowPairResult(
            previousLow1080: finalLowPrev, currentLow1080: finalLowCurr,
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
        let dilateRadius: Int32 = target.width <= Self.pan864pAdaptiveFlowScaleSize.width ? 2 : 3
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
            size: fastFlowScaleSize, selectPairIDs: selectPairIDs,
            persistReferencePrevious: persistReferencePrevious,
            persistReferenceCurrent: persistReferenceCurrent)
    }

    /// Downscales 4K NV12 to 1080p on CPU SIMD for L2 (720p ANE VT + 1080p media-engine motion).
}
