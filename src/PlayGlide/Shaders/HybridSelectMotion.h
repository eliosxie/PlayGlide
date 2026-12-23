// Shared motion-vector selection & static-HUD analysis kernel body included by both
// `selectMotion` (HybridShaders.metal) and `previewSelectMotion` (PreviewShaders.metal).
// Callers must define:
//   PG_SELECT_HAS_FORWARD, PG_SELECT_SAMPLE_MID, PG_SELECT_CHROMATIC_RESCUE,
//   PG_SELECT_HAS_ANCHOR_PARAM (0 or 1), PG_SELECT_USE_ANCHOR_MAP,
//   PG_SELECT_FLAGS, PG_SELECT_RESTORE_STATIC, PG_SELECT_COMPUTE_FASTPATH
#if PG_SELECT_HAS_ANCHOR_PARAM
#define PG_READ_ANCHOR_BITS(coord) uint(fma(float(anchorMap.read(coord).r), 255.0f, 0.5f))
#else
#define PG_READ_ANCHOR_BITS(coord) ((void)(coord), 0u)
#endif
    uint w = detailOut.get_width(), h = detailOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 lowSize = float2(lowA.get_width(), lowA.get_height());
    float2 lowStep = 1.0f / lowSize;
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    uint motionFlags = PG_SELECT_FLAGS;
    uint hdrMode = motionFlags & 3u;
    constexpr bool hudDehalo = true;
    constexpr bool safeFinite = true;
    constexpr bool strictFB = true;
    constexpr bool mvGridAlign = true;
    constexpr bool motionOOBGuard = true;
    constexpr bool staticContourGuard = true;
    constexpr bool bilateralFlowRescue = true;
    constexpr bool subpixelMVRefine = true;
    const bool hd1080SharpnessRescue = !PG_SELECT_SAMPLE_MID;
    constexpr bool chromaStaticAnchor = true;
    bool preVTActive = (motionFlags & 32768u) != 0u;
    bool lowStaticPanGuard = (motionFlags & 262144u) != 0u;
    bool fastPanRescue96 = (motionFlags & 524288u) != 0u;
    bool inlineAnchorChroma = (motionFlags & 1048576u) != 0u;
    bool lowStatic = false;
    bool hasCachedAnchorBits = false;
    uint cachedAnchorBits = 0u;
    if (PG_SELECT_RESTORE_STATIC) {
        bool skipLowBlur = false;
        if (PG_SELECT_COMPUTE_FASTPATH && PG_SELECT_USE_ANCHOR_MAP && (PG_SELECT_SAMPLE_MID || preVTActive)) {
            cachedAnchorBits = PG_READ_ANCHOR_BITS(gid);
            hasCachedAnchorBits = true;
            skipLowBlur = (cachedAnchorBits & 1u) == 0u;
        }
        if (!skipLowBlur) {
            half3 la = lowBlur(lowA, lowAChroma, uv, hdrMode);
            half3 lb = lowBlur(lowB, lowBChroma, uv, hdrMode);
            lowStatic = length(la - lb) < half(0.012);
        }
    }
    float fwdScale = motionScale.z;
    float2 gridSize = float2(motion.get_width(), motion.get_height());
    float2 gridStep = 1.0f / gridSize;
    float2 mvUVScale = float2(1.0f);
    float2 fwdMVUVScale = float2(1.0f);
    if (mvGridAlign) {
        float blockPx = (1.0f / max(motionScale.x * gridSize.x, 1e-6f)) > 8.0f ? 16.0f : 4.0f;
        mvUVScale = clamp(1.0f / (motionScale.xy * gridSize * blockPx), float2(0.5f), float2(1.0f));
        if (PG_SELECT_HAS_FORWARD) {
            float2 fwdGridSize = float2(forwardMotion.get_width(), forwardMotion.get_height());
            float2 fwdMotionSize = (1.0f / max(motionScale.xy, float2(1e-6f))) / max(fwdScale, 1e-6f);
            float fwdBlockPx = (fwdMotionSize.x / max(fwdGridSize.x, 1e-6f)) > 8.0f ? 16.0f : 4.0f;
            fwdMVUVScale = clamp(fwdMotionSize / (fwdGridSize * fwdBlockPx), float2(0.5f), float2(1.0f));
        }
    }
    float2 mvUV = uv * mvUVScale;
    float2 fwdMVUV = uv * fwdMVUVScale;
    half2 centerRaw = motion.sample(nearestSampler, mvUV).rg;
    float2 centerV = float2(centerRaw);
    bool centerFinite = isFiniteMotion(centerRaw, centerV, safeFinite);
    bool centerSmall = !centerFinite || (abs(centerV.x) < 0.25f && abs(centerV.y) < 0.25f);
    half2 centerFwdRaw = PG_SELECT_HAS_FORWARD
        ? forwardMotion.sample(nearestSampler, fwdMVUV).rg : half2(half(0.0));
    float2 centerFwdV = PG_SELECT_HAS_FORWARD ? -float2(centerFwdRaw) * fwdScale : float2(0.0f);
    float2 gridFrac = fract(mvUV * gridSize);
    float sx = gridFrac.x < 0.5f ? -1.0f : 1.0f;
    float sy = gridFrac.y < 0.5f ? -1.0f : 1.0f;
    if (staticContourGuard && lowStatic) {
        float maxLocalMV = centerFinite ? length(centerV) : 0.0f;
        if (lowStaticPanGuard && PG_SELECT_HAS_FORWARD && isFiniteMotion(centerFwdRaw, centerFwdV, safeFinite)) {
            maxLocalMV = max(maxLocalMV, length(centerFwdV));
        }
        const float2 localMVOffsets[4] = {
            float2(sx, 0.0f), float2(0.0f, sy), float2(-sx, 0.0f), float2(0.0f, -sy)
        };
        for (int n = 0; n < 4; ++n) {
            half2 nr = motion.sample(nearestSampler, mvUV + localMVOffsets[n] * gridStep).rg;
            float2 nv = float2(nr);
            if (isFiniteMotion(nr, nv, safeFinite)) {
                maxLocalMV = max(maxLocalMV, length(nv));
            }
        }
        half lmY = PG_SELECT_SAMPLE_MID ? lowMid.sample(linearSampler, uv).r : lowMid.read(gid).r;
        half laY = lowA.sample(linearSampler, uv).r;
        half midDiff = abs(lmY - laY) * half(255.0 / 219.0);
        if (inlineAnchorChroma && PG_SELECT_CHROMATIC_RESCUE) {
            half2 lmC = lowMidChroma.sample(linearSampler, uv).rg;
            half2 laC = lowAChroma.sample(linearSampler, uv).rg;
            midDiff = max(midDiff, max(abs(lmC.x - laC.x), abs(lmC.y - laC.y)) * half(255.0 / 224.0));
        }
        // On actively panning frames (720p fast-pan or Pre-VT panning), enforce static-contrast
        // anchor verification on BOTH precomputed and inline selectMotion paths when enabled so
        // flat skies with MV=0 aperture ambiguity never false-lock as blocky 32x32 static islands.
        bool needsAnchorCheck = ((inlineAnchorChroma ? true : PG_SELECT_USE_ANCHOR_MAP) && (PG_SELECT_SAMPLE_MID || preVTActive))
            || (lowStaticPanGuard && maxLocalMV >= 2.0f)
            || midDiff >= half(0.024);
        if (!needsAnchorCheck && maxLocalMV >= 1.25f) {
            if (midDiff >= half(0.010)) {
                needsAnchorCheck = true;
            } else {
                half gE = abs(lowA.sample(linearSampler, uv + float2( lowStep.x, 0.0f)).r - laY);
                half gW = abs(lowA.sample(linearSampler, uv + float2(-lowStep.x, 0.0f)).r - laY);
                half gS = abs(lowA.sample(linearSampler, uv + float2(0.0f,  lowStep.y)).r - laY);
                half gN = abs(lowA.sample(linearSampler, uv + float2(0.0f, -lowStep.y)).r - laY);
                needsAnchorCheck = max(max(gE, gW), max(gS, gN)) * half(255.0 / 219.0) >= half(0.014);
            }
        }
        bool chromaAnchorHit = false;
        bool persistentHUD = false;
        bool hasPDAnchor = false;
        if (needsAnchorCheck) {
            if (PG_SELECT_USE_ANCHOR_MAP) {
                uint anchorBits = hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid);
                lowStatic = (anchorBits & 1u) != 0u;
                chromaAnchorHit = (anchorBits & 4u) != 0u;
                persistentHUD = (anchorBits & 8u) != 0u;
                hasPDAnchor = preVTActive && ((anchorBits & 0xf0u) != 0u);
            } else {
                uint anchorKind = staticContrastAnchorKind(
                    lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, chromaStaticAnchor);
                lowStatic = anchorKind != 0u;
                chromaAnchorHit = anchorKind == 2u;
            }
        }
        if (lowStaticPanGuard && preVTActive && lowStatic && !persistentHUD && !chromaAnchorHit && midDiff >= half(0.035)
            && (PG_SELECT_SAMPLE_MID || maxLocalMV >= 2.5f)) {
            // Once Pre-VT HUD persistence is active, reject single-pair achromatic accidental
            // coincidences on panning scenes (e.g. a moving dark shadow or textured background
            // temporarily matching frame A/B at uv while VT midpoint strongly disagrees): real
            // persistent HUD (bit 3) and chromatic HUD (bit 2) remain locked, eliminating jagged
            // static false-latch blotches without eroding un-warmed HUD digits before Pre-VT.
            lowStatic = false;
        }
        if (persistentHUD) {
            // Exact UI/world conservation law: pixels stripped by Pre-VT inpainting (bit 3) are
            // multi-frame persistent static HUD overlays and must unconditionally restore static lock
            // on both 720p and 1056p despite 16x16 macroblock MV bleed or bilateral background matches.
            detailOut.write(half4(half(0.0), half(0.0), half(2.0), half(0.0)), gid);
            return;
        }
        if (chromaAnchorHit && chromaStaticAnchor && !centerSmall) {
            // Saturated low-luma HUD icons can suffer 16x16 macroblock MV bleed from surrounding
            // moving background flow. Require a verified chromatic static anchor plus >= 2
            // surrounding +/-2 macroblocks carrying moving flow before restoring static lock.
            int movingRing = 0;
            const float2 bgCheck[4] = {
                float2(2.0f, 0.0f), float2(-2.0f, 0.0f), float2(0.0f, 2.0f), float2(0.0f, -2.0f)
            };
            for (int r = 0; r < 4; ++r) {
                half2 rr = motion.sample(nearestSampler, mvUV + bgCheck[r] * gridStep).rg;
                float2 fv = float2(rr);
                if (isFiniteMotion(rr, fv, safeFinite) && length(fv) >= 2.0f) {
                    movingRing += 1;
                }
            }
            if (movingRing >= 2) {
                detailOut.write(
                    half4(half(0.0), half(0.0), hasPDAnchor ? half(6.0) : half(2.0), half(0.0)), gid);
                return;
            }
        }
    }
    if (lowStatic && centerSmall) {
        half zOut = half(2.0);
        if (PG_SELECT_USE_ANCHOR_MAP && preVTActive
            && ((hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid)) & 0xf0u) != 0u) {
            zOut += half(4.0);
        }
        detailOut.write(half4(half(0.0), half(0.0), zOut, half(0.0)), gid);
        return;
    }
    float t = weights.x;
    bool exactPhaseActive = (motionFlags & 131072u) != 0u;
    float phaseDelta = exactPhaseActive ? (t - clamp(floor(t * 8.0f + 0.5f), 1.0f, 7.0f) * 0.125f) : 0.0f;
    half m0, m1, m2, m3, m4;
    if (PG_SELECT_SAMPLE_MID) {
        m0 = lowMid.sample(linearSampler, uv).r;
        m1 = lowMid.sample(linearSampler, uv + float2(lowStep.x, 0.0f)).r;
        m2 = lowMid.sample(linearSampler, uv - float2(lowStep.x, 0.0f)).r;
        m3 = lowMid.sample(linearSampler, uv + float2(0.0f, lowStep.y)).r;
        m4 = lowMid.sample(linearSampler, uv - float2(0.0f, lowStep.y)).r;
    } else {
        uint x0 = gid.x, y0 = gid.y;
        uint xm = x0 > 0 ? x0 - 1 : 0;
        uint xp = x0 + 1 < w ? x0 + 1 : w - 1;
        uint ym = y0 > 0 ? y0 - 1 : 0;
        uint yp = y0 + 1 < h ? y0 + 1 : h - 1;
        m0 = lowMid.read(uint2(x0, y0)).r;
        m1 = lowMid.read(uint2(xp, y0)).r;
        m2 = lowMid.read(uint2(xm, y0)).r;
        m3 = lowMid.read(uint2(x0, yp)).r;
        m4 = lowMid.read(uint2(x0, ym)).r;
    }
    half wg1 = half(1.0) / (half(1.0) + half(16.0) * abs(m1 - m0));
    half wg2 = half(1.0) / (half(1.0) + half(16.0) * abs(m2 - m0));
    half wg3 = half(1.0) / (half(1.0) + half(16.0) * abs(m3 - m0));
    half wg4 = half(1.0) / (half(1.0) + half(16.0) * abs(m4 - m0));
    half invW = half(1.0) / (half(1.0) + wg1 + wg2 + wg3 + wg4);
    // Quadrant-nearest 2x2 macroblocks cover horizontal, vertical and diagonal object silhouettes
    // in 4 probes; only residual thin-object edges fall through to forward and opposite cardinals.
    const float2 probeOffsets[6] = {
        float2(0.0f, 0.0f), float2(sx, 0.0f), float2(0.0f, sy), float2(sx, sy),
        float2(-sx, 0.0f), float2(0.0f, -sy)
    };
    float2 bestDUV = float2(0.0f);
    float2 bestV = float2(0.0f);
    half bestScore = half(1.0);
    half bestErrA = half(1.0);
    half bestErrB = half(1.0);
    float2 lastV = float2(1e6f);
    int totalCandidates = PG_SELECT_HAS_FORWARD ? 7 : 6;
    for (int i = 0; i < totalCandidates; ++i) {
        if (i == 4 && bestScore < half(0.015)) break;
        if (i == 5 && bestScore < half(0.022)) break;
        half2 rawV;
        float2 v;
        if (i == 0) {
            rawV = centerRaw;
            v = centerV;
        } else if (i < 4) {
            rawV = motion.sample(nearestSampler, mvUV + probeOffsets[i] * gridStep).rg;
            v = float2(rawV);
        } else if (PG_SELECT_HAS_FORWARD && i == 4) {
            rawV = centerFwdRaw;
            v = centerFwdV;
        } else {
            int idx = PG_SELECT_HAS_FORWARD ? (i - 1) : i;
            rawV = motion.sample(nearestSampler, mvUV + probeOffsets[idx] * gridStep).rg;
            v = float2(rawV);
        }
        if (!isFiniteMotion(rawV, v, safeFinite) || (abs(v.x) < 0.25f && abs(v.y) < 0.25f)) continue;
        if (i > 0 && ((centerFinite && abs(v.x - centerV.x) < 0.25f && abs(v.y - centerV.y) < 0.25f)
                   || (abs(v.x - lastV.x) < 0.25f && abs(v.y - lastV.y) < 0.25f)
                   || (abs(v.x - bestV.x) < 0.25f && abs(v.y - bestV.y) < 0.25f))) continue;
        lastV = v;
        float2 dUV = v * motionScale.xy;
        float2 uvA = uv + t * dUV;
        float2 uvB = uv - (1.0f - t) * dUV;
        bool validA = !motionOOBGuard || uvInBounds(uvA);
        bool validB = !motionOOBGuard || uvInBounds(uvB);
        if (!validA && !validB) continue;
        half cm0 = m0, cm1 = m1, cm2 = m2, cm3 = m3, cm4 = m4;
        half cwg1 = wg1, cwg2 = wg2, cwg3 = wg3, cwg4 = wg4, cinvW = invW;
        if (exactPhaseActive) {
            float2 uvMid = uv + phaseDelta * dUV;
            if (!motionOOBGuard || uvInBounds(uvMid)) {
                sampleMidPatch5(lowMid, uvMid, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW);
            }
        }
        half eA = validA ? patchDiff(lowA, uvA, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW) : half(1.0);
        half eB = validB ? patchDiff(lowB, uvB, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW) : half(1.0);
        half score = min(eA, eB) + half(0.5) * max(eA, eB);
        if (score < bestScore) {
            bestScore = score;
            bestDUV = dUV;
            bestV = v;
            bestErrA = eA;
            bestErrB = eB;
            if (score < half(0.010)) break;
        }
    }
    if (hudDehalo && bestScore >= half(0.015) && (abs(bestV.x) >= 0.25f || abs(bestV.y) >= 0.25f)) {
        float2 uvA = uv + t * bestDUV;
        float2 uvB = uv - (1.0f - t) * bestDUV;
        if (bestErrB < half(0.018) && bestErrA > bestErrB + half(0.025)) {
            if (!motionOOBGuard || uvInBounds(uvA)) {
                half occA = abs(lowA.sample(linearSampler, uvA).r - lowB.sample(linearSampler, uvA).r)
                    * half(255.0 / 219.0);
                if (occA < half(0.025)) { bestScore = min(bestScore, bestErrB + half(0.006)); }
            }
        } else if (bestErrA < half(0.018) && bestErrB > bestErrA + half(0.025)) {
            if (!motionOOBGuard || uvInBounds(uvB)) {
                half occB = abs(lowA.sample(linearSampler, uvB).r - lowB.sample(linearSampler, uvB).r)
                    * half(255.0 / 219.0);
                if (occB < half(0.025)) { bestScore = min(bestScore, bestErrA + half(0.006)); }
            }
        }
    }
    if (hudDehalo && centerSmall && !lowStatic && bestScore >= half(0.015)) {
        // Gate far-distance (+/-2..3 macroblock) background probes on local spatial contrast plus a nearby
        // static stroke anchor so dark or subtly moving MV=0 backgrounds never pay 80 extra texture fetches.
        const float2 gateOffsets[9] = {
            float2(0.0f, 0.0f),
            float2(0.25f, 0.0f), float2(-0.25f, 0.0f), float2(0.0f, 0.25f), float2(0.0f, -0.25f),
            float2(0.50f, 0.0f), float2(-0.50f, 0.0f), float2(0.0f, 0.50f), float2(0.0f, -0.50f)
        };
        half minA = half(1.0), maxA = half(0.0);
        half minB = half(1.0), maxB = half(0.0);
        half minStaticDiff = half(1.0);
        for (int g = 0; g < 9; ++g) {
            float2 gp = uv + gateOffsets[g] * gridStep;
            half ga = lowA.sample(linearSampler, gp).r;
            half gb = lowB.sample(linearSampler, gp).r;
            minA = min(minA, ga);
            maxA = max(maxA, ga);
            minB = min(minB, gb);
            maxB = max(maxB, gb);
            minStaticDiff = min(minStaticDiff, abs(ga - gb));
        }
        half spatialContrast = max(maxA - minA, maxB - minB) * half(255.0 / 219.0);
        bool nearHighContrastHUD = spatialContrast >= half(0.18)
            && (minStaticDiff * half(255.0 / 219.0)) < half(0.045);
        // Static high-contrast HUD text locks its 16x16 macroblock (32x32 at 4K) to MV=0.
        // Step 2-3 macroblocks past text rows to borrow background MV and allow unoccluded
        // single-sided matches when the opposite endpoint lands on static HUD text.
        const float2 hudOffsets[8] = {
            float2(0.0f, 2.0f), float2(0.0f, -2.0f), float2(0.0f, 3.0f), float2(0.0f, -3.0f),
            float2(2.0f, 0.0f), float2(-2.0f, 0.0f), float2(3.0f, 0.0f), float2(-3.0f, 0.0f)
        };
        float2 hudLastV = float2(1e6f);
        for (int k = 0; nearHighContrastHUD && k < 8; ++k) {
            half2 rawV = motion.sample(nearestSampler, mvUV + hudOffsets[k] * gridStep).rg;
            float2 v = float2(rawV);
            if (!isFiniteMotion(rawV, v, safeFinite) || (abs(v.x) < 0.25f && abs(v.y) < 0.25f)) continue;
            if ((abs(v.x - hudLastV.x) < 0.25f && abs(v.y - hudLastV.y) < 0.25f)
                || (abs(v.x - bestV.x) < 0.25f && abs(v.y - bestV.y) < 0.25f)) continue;
            hudLastV = v;
            float2 dUV = v * motionScale.xy;
            float2 uvA = uv + t * dUV;
            float2 uvB = uv - (1.0f - t) * dUV;
            bool validA = !motionOOBGuard || uvInBounds(uvA);
            bool validB = !motionOOBGuard || uvInBounds(uvB);
            if (!validA && !validB) continue;
            half cm0 = m0, cm1 = m1, cm2 = m2, cm3 = m3, cm4 = m4;
            half cwg1 = wg1, cwg2 = wg2, cwg3 = wg3, cwg4 = wg4, cinvW = invW;
            if (exactPhaseActive) {
                float2 uvMid = uv + phaseDelta * dUV;
                if (!motionOOBGuard || uvInBounds(uvMid)) {
                    sampleMidPatch5(lowMid, uvMid, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW);
                }
            }
            half eA = validA ? patchDiff(lowA, uvA, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW) : half(1.0);
            half eB = validB ? patchDiff(lowB, uvB, lowStep, cm0, cm1, cm2, cm3, cm4, cwg1, cwg2, cwg3, cwg4, cinvW) : half(1.0);
            half score = min(eA, eB) + half(0.5) * max(eA, eB);
            if (eB < half(0.018) && eA > eB + half(0.025) && validA) {
                half occA = abs(lowA.sample(linearSampler, uvA).r - lowB.sample(linearSampler, uvA).r)
                    * half(255.0 / 219.0);
                if (occA < half(0.025)) { score = min(score, eB + half(0.006)); }
            } else if (eA < half(0.018) && eB > eA + half(0.025) && validB) {
                half occB = abs(lowA.sample(linearSampler, uvB).r - lowB.sample(linearSampler, uvB).r)
                    * half(255.0 / 219.0);
                if (occB < half(0.025)) { score = min(score, eA + half(0.006)); }
            }
            if (score < bestScore) {
                bestScore = score;
                bestDUV = dUV;
                bestV = v;
                bestErrA = eA;
                bestErrB = eB;
                if (score < half(0.010)) break;
            }
        }
    }
    // Two-level (1056p -> 4K) Tikhonov-damped Symmetric Bilateral LK sub-pixel MV refinement
    // (mirror of PreviewShaders.metal previewSelectMotion for bit-exact precomputeMotionDetail parity).
    bool cachedBiLowValid = false;
    half cachedBiLowErr = half(1.0), cachedBiLowY = half(0.0), cachedBiLowCon = half(0.0), cachedBiLowLap = half(0.0);
    if (subpixelMVRefine && !lowStatic && (abs(bestV.x) >= 0.25f || abs(bestV.y) >= 0.25f)) {
        half midMin = min(m0, min(min(m1, m2), min(m3, m4)));
        half midMax = max(m0, max(max(m1, m2), max(m3, m4)));
        half midSpan = (midMax - midMin) * half(255.0 / 219.0);
        if (midSpan >= half(0.038) || bestScore >= half(0.012)) {
            half eBi0 = half(1.0), biY0 = half(0.0), biCon0 = half(0.0), biLap0 = half(0.0);
            if (bilateralPatchEval(
                lowA, lowAChroma, lowB, lowBChroma, uv, bestDUV, t, lowStep, motionOOBGuard,
                eBi0, biY0, biCon0, biLap0)) {
                cachedBiLowValid = true;
                cachedBiLowErr = eBi0;
                cachedBiLowY = biY0;
                cachedBiLowCon = biCon0;
                cachedBiLowLap = biLap0;
                if (eBi0 > half(0.012)) {
                    float2 rv = bestV;
                    bool refValid = lkStep(lowA, lowB, uv, motionScale.xy, t, motionOOBGuard, 1.5f, rv);
                    bool runL0 = refValid && (midSpan >= half(0.095) || biCon0 >= half(0.18));
                    if (refValid) {
                        float2 tot0 = rv - bestV;
                        float tot0Len = length(tot0);
                        if (tot0Len > 2.25f) rv = bestV + tot0 * (2.25f / tot0Len);
                        if (runL0) {
                            refValid = lkStep(fullA, fullB, uv, motionScale.xy, t, motionOOBGuard, 2.0f, rv);
                        } else {
                            refValid = lkStep(lowA, lowB, uv, motionScale.xy, t, motionOOBGuard, 1.0f, rv);
                        }
                        float2 tot1 = rv - bestV;
                        float tot1Len = length(tot1);
                        if (tot1Len > 2.25f) rv = bestV + tot1 * (2.25f / tot1Len);
                    }
                    if (refValid && length(rv - bestV) >= 0.05f) {
                        float2 rDUV = rv * motionScale.xy;
                        float2 rUVA = uv + t * rDUV;
                        float2 rUVB = uv - (1.0f - t) * rDUV;
                        half eBi1 = half(1.0), biY1 = half(0.0), biCon1 = half(0.0), biLap1 = half(0.0);
                        if (bilateralPatchEval(
                            lowA, lowAChroma, lowB, lowBChroma, uv, rDUV, t, lowStep, motionOOBGuard,
                            eBi1, biY1, biCon1, biLap1)
                            && eBi1 < eBi0 * half(0.88) && eBi1 < half(0.042)) {
                            float2 origUVA = uv + t * bestDUV;
                            float2 origUVB = uv - (1.0f - t) * bestDUV;
                            half2 cD0 = abs(lowAChroma.sample(linearSampler, origUVA).rg
                                          - lowBChroma.sample(linearSampler, origUVB).rg) * half(255.0 / 224.0);
                            half2 cD1 = abs(lowAChroma.sample(linearSampler, rUVA).rg
                                          - lowBChroma.sample(linearSampler, rUVB).rg) * half(255.0 / 224.0);
                            if (max(cD1.x, cD1.y) <= max(cD0.x, cD0.y) + half(0.012)) {
                                half rm0 = m0, rm1 = m1, rm2 = m2, rm3 = m3, rm4 = m4;
                                half rwg1 = wg1, rwg2 = wg2, rwg3 = wg3, rwg4 = wg4, rinvW = invW;
                                if (exactPhaseActive) {
                                    float2 uvMid1 = uv + phaseDelta * rDUV;
                                    if (!motionOOBGuard || uvInBounds(uvMid1)) {
                                        sampleMidPatch5(
                                            lowMid, uvMid1, lowStep, rm0, rm1, rm2, rm3, rm4,
                                            rwg1, rwg2, rwg3, rwg4, rinvW);
                                    }
                                }
                                half eA1 = patchDiff(lowA, rUVA, lowStep, rm0, rm1, rm2, rm3, rm4, rwg1, rwg2, rwg3, rwg4, rinvW);
                                half eB1 = patchDiff(lowB, rUVB, lowStep, rm0, rm1, rm2, rm3, rm4, rwg1, rwg2, rwg3, rwg4, rinvW);
                                half score1 = min(eA1, eB1) + half(0.5) * max(eA1, eB1);
                                if (score1 <= bestScore + half(0.014)
                                    && eA1 <= bestErrA + half(0.020)
                                    && eB1 <= bestErrB + half(0.020)) {
                                    bestV = rv;
                                    bestDUV = rDUV;
                                    bestErrA = eA1;
                                    bestErrB = eB1;
                                    bestScore = score1;
                                    cachedBiLowErr = eBi1;
                                    cachedBiLowY = biY1;
                                    cachedBiLowCon = biCon1;
                                    cachedBiLowLap = biLap1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    half wA = reverseSmoothstep(half(0.045), half(0.010), bestErrA);
    half wB = reverseSmoothstep(half(0.045), half(0.010), bestErrB);
    float2 finalUVA = uv + t * bestDUV;
    float2 finalUVB = uv - (1.0f - t) * bestDUV;
    if (motionOOBGuard) {
        if (!uvInBounds(finalUVA)) wA = half(0.0);
        if (!uvInBounds(finalUVB)) wB = half(0.0);
    }
    bool hudDisoccluded = false;
    bool chromaDisagrees = false;
    if (staticContourGuard && hudDehalo && !lowStatic && !centerSmall && bestScore < half(0.012)
        && (!motionOOBGuard || (uvInBounds(finalUVA) && uvInBounds(finalUVB)))) {
        half2 cAB = abs(lowAChroma.sample(linearSampler, finalUVA).rg - lowBChroma.sample(linearSampler, finalUVB).rg)
            * half(255.0 / 224.0);
        chromaDisagrees = max(cAB.x, cAB.y) >= half(0.035);
    }
    if (staticContourGuard && hudDehalo && !lowStatic && (centerSmall || bestScore >= half(0.012) || chromaDisagrees)) {
        // Occlusion-aware HUD edge disocclusion reconstruction (independent of corrupted lowMid):
        // With precomputed `anchorMap`, check 8 1-byte static-anchor reads FIRST so non-HUD moving pixels
        // skip the motion ring and 9x9 consensus loop entirely; without `anchorMap`, check L1 motion ring first.
        bool proceedHUDDisocc = true;
        if (PG_SELECT_USE_ANCHOR_MAP) {
            bool nearAnchor = false;
            const int2 nearHUDPx[8] = {
                int2(-8, 0), int2(8, 0), int2(0, -8), int2(0, 8),
                int2(-16, 0), int2(16, 0), int2(0, -16), int2(0, 16)
            };
            for (int g = 0; g < 8; ++g) {
                int2 p = int2(gid) + nearHUDPx[g];
                if (motionOOBGuard && (p.x < 0 || p.x >= int(w) || p.y < 0 || p.y >= int(h))) continue;
                uint2 cp = uint2(clamp(p, int2(0), int2(int(w) - 1, int(h) - 1)));
                if ((PG_READ_ANCHOR_BITS(cp) & 2u) != 0u) {
                    nearAnchor = true;
                    break;
                }
            }
            proceedHUDDisocc = nearAnchor;
        }
        if (proceedHUDDisocc) {
        const float2 ringOffsets[8] = {
            float2(2.0f, 0.0f), float2(-2.0f, 0.0f), float2(0.0f, 2.0f), float2(0.0f, -2.0f),
            float2(3.0f, 0.0f), float2(-3.0f, 0.0f), float2(0.0f, 3.0f), float2(0.0f, -3.0f)
        };
        half2 candVs[9];
        int candCount = 0;
        if (centerFinite && length(centerV) >= 6.0f) {
            candVs[candCount++] = centerRaw;
        }
        for (int r = 0; r < 8; ++r) {
            half2 rv = motion.sample(nearestSampler, mvUV + ringOffsets[r] * gridStep).rg;
            float2 fv = float2(rv);
            if (isFiniteMotion(rv, fv, safeFinite) && length(fv) >= 6.0f) {
                candVs[candCount++] = rv;
            }
        }
        float2 bgV = float2(0.0f);
        int bestSupport = 0;
        float bestBgMag = 0.0f;
        if (candCount >= 3) {
            for (int i = 0; i < candCount; ++i) {
                float2 ci = float2(candVs[i]);
                float mag = length(ci);
                float tol = max(2.5f, 0.22f * mag);
                int support = 0;
                float2 sumV = float2(0.0f);
                for (int j = 0; j < candCount; ++j) {
                    float2 cj = float2(candVs[j]);
                    if (length(cj - ci) <= tol) {
                        support += 1;
                        sumV += cj;
                    }
                }
                if (support >= 3 && (support > bestSupport || (support == bestSupport && mag > bestBgMag))) {
                    bestSupport = support;
                    bestBgMag = mag;
                    bgV = sumV / float(support);
                }
            }
        }
        if (bestSupport >= 3) {
            bool nearStaticHUD = PG_SELECT_USE_ANCHOR_MAP;
            if (!PG_SELECT_USE_ANCHOR_MAP) {
                const float2 nearHUDOffsets[8] = {
                    float2(-0.5f, 0.0f), float2(0.5f, 0.0f), float2(0.0f, -0.5f), float2(0.0f, 0.5f),
                    float2(-1.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, -1.0f), float2(0.0f, 1.0f)
                };
                for (int g = 0; g < 8; ++g) {
                    float2 gp = uv + nearHUDOffsets[g] * gridStep;
                    if (motionOOBGuard && !uvInBounds(gp)) continue;
                    half dgpY = abs(lowA.sample(linearSampler, gp).r - lowB.sample(linearSampler, gp).r)
                        * half(255.0 / 219.0);
                    if (dgpY < half(0.014)) {
                        half2 dgpC = abs(lowAChroma.sample(linearSampler, gp).rg - lowBChroma.sample(linearSampler, gp).rg)
                            * half(255.0 / 224.0);
                        if (max(dgpC.x, dgpC.y) < half(0.014)
                            && hasStaticContrastAnchor(lowA, lowAChroma, lowB, lowBChroma, gp, lowStep, chromaStaticAnchor)) {
                            nearStaticHUD = true;
                            break;
                        }
                    }
                }
            }
            if (nearStaticHUD) {
                float2 bgDUV = bgV * motionScale.xy;
                float2 bgUVA = uv + t * bgDUV;
                float2 bgUVB = uv - (1.0f - t) * bgDUV;
                if ((!motionOOBGuard || (uvInBounds(bgUVA) && uvInBounds(bgUVB)))) {
                    half occAY = abs(lowA.sample(linearSampler, bgUVA).r - lowB.sample(linearSampler, bgUVA).r)
                        * half(255.0 / 219.0);
                    half2 occAC = abs(lowAChroma.sample(linearSampler, bgUVA).rg - lowBChroma.sample(linearSampler, bgUVA).rg)
                        * half(255.0 / 224.0);
                    bool staticAtA = occAY < half(0.014) && max(occAC.x, occAC.y) < half(0.014)
                        && hasStaticContrastAnchor(lowA, lowAChroma, lowB, lowBChroma, bgUVA, lowStep, chromaStaticAnchor);
                    half occBY = abs(lowA.sample(linearSampler, bgUVB).r - lowB.sample(linearSampler, bgUVB).r)
                        * half(255.0 / 219.0);
                    half2 occBC = abs(lowAChroma.sample(linearSampler, bgUVB).rg - lowBChroma.sample(linearSampler, bgUVB).rg)
                        * half(255.0 / 224.0);
                    bool staticAtB = occBY < half(0.014) && max(occBC.x, occBC.y) < half(0.014)
                        && hasStaticContrastAnchor(lowA, lowAChroma, lowB, lowBChroma, bgUVB, lowStep, chromaStaticAnchor);
                    float bgTol = max(4.0f, 0.35f * bestBgMag);
                    if (staticAtA && !staticAtB) {
                        half2 rawAtB = motion.sample(nearestSampler, bgUVB * mvUVScale).rg;
                        float2 vAtB = float2(rawAtB);
                        bool bgOK = occBY >= half(0.025) || max(occBC.x, occBC.y) >= half(0.025)
                            || (isFiniteMotion(rawAtB, vAtB, safeFinite)
                                && (length(vAtB - bgV) <= bgTol
                                    || (length(vAtB) < 0.25f
                                        && !hasStaticContrastAnchor(
                                            lowA, lowAChroma, lowB, lowBChroma, bgUVB, lowStep, chromaStaticAnchor))));
                        if (bgOK) {
                            hudDisoccluded = true;
                            bestDUV = bgDUV;
                            bestV = bgV;
                            finalUVA = bgUVA;
                            finalUVB = bgUVB;
                            wA = half(0.0);
                            wB = half(1.0);
                        }
                    } else if (staticAtB && !staticAtA) {
                        half2 rawAtA = PG_SELECT_HAS_FORWARD
                            ? forwardMotion.sample(nearestSampler, bgUVA * fwdMVUVScale).rg
                            : motion.sample(nearestSampler, bgUVA * mvUVScale).rg;
                        float2 vAtA = PG_SELECT_HAS_FORWARD ? -float2(rawAtA) * fwdScale : float2(rawAtA);
                        bool bgOK = occAY >= half(0.025) || max(occAC.x, occAC.y) >= half(0.025)
                            || (isFiniteMotion(rawAtA, vAtA, safeFinite)
                                && (length(vAtA - bgV) <= bgTol
                                    || (length(vAtA) < 0.25f
                                        && !hasStaticContrastAnchor(
                                            lowA, lowAChroma, lowB, lowBChroma, bgUVA, lowStep, chromaStaticAnchor))));
                        if (bgOK) {
                            hudDisoccluded = true;
                            bestDUV = bgDUV;
                            bestV = bgV;
                            finalUVA = bgUVA;
                            finalUVB = bgUVB;
                            wA = half(1.0);
                            wB = half(0.0);
                        }
                    }
                }
            }
        }
        }
    }
    bool strictFBFailed = false;
    bool fbBwdValidOK = false;
    if (!hudDisoccluded && PG_SELECT_HAS_FORWARD && (wA + wB > half(0.02))) {
        half2 rawAB = forwardMotion.sample(nearestSampler, finalUVA * fwdMVUVScale).rg;
        half2 rawBA = motion.sample(nearestSampler, finalUVB * mvUVScale).rg;
        float2 vABatA = float2(rawAB) * fwdScale;
        float2 vBAatB = float2(rawBA);
        float bestMag = length(bestV);
        float fbThresh = max(2.5f, 0.25f * bestMag);
        bool validAB = isFiniteMotion(rawAB, vABatA, safeFinite) && (!motionOOBGuard || uvInBounds(finalUVA));
        bool validBA = isFiniteMotion(rawBA, vBAatB, safeFinite) && (!motionOOBGuard || uvInBounds(finalUVB));
        float fbA = validAB ? length(vABatA + bestV) : 0.0f;
        float fbB = validBA ? length(vBAatB - bestV) : 0.0f;
        fbBwdValidOK = validBA && fbB <= max(3.5f, 0.30f * bestMag);
        bool asymmetricA = validAB && bestErrA > bestErrB + half(0.005);
        bool asymmetricB = validBA && bestErrB > bestErrA + half(0.005);
        if (asymmetricA && fbA > fbThresh) {
            wA *= half(1.0f - smoothstep(fbThresh, fbThresh * 2.0f, fbA));
        }
        if (asymmetricB && fbB > fbThresh) {
            wB *= half(1.0f - smoothstep(fbThresh, fbThresh * 2.0f, fbB));
        }
        if (strictFB && validAB && validBA) {
            float strictThresh = max(3.0f, 0.28f * bestMag);
            float fbMin = min(fbA, fbB);
            if (fbMin > strictThresh) {
                strictFBFailed = true;
                half bilateralDecay = half(1.0f - smoothstep(strictThresh, strictThresh * 2.0f, fbMin));
                wA *= bilateralDecay;
                wB *= bilateralDecay;
            }
        }
    }
    bool bilateralRescued = false;
    if (!PG_SELECT_SAMPLE_MID && hd1080SharpnessRescue && !hudDisoccluded && !lowStatic && !strictFBFailed
        && min(wA, wB) < half(0.90) && (cachedBiLowValid || bestScore >= half(0.020))) {
        // Scale-consistent (1056p vs 1056p, Burt & Adelson 1983) VT sharpness-collapse &
        // fast-icon bilateral rescue (bit-exact mirror of PreviewShaders.metal previewSelectMotion).
        float2 candV = bestV;
        float2 candDUV = bestDUV;
        bool usedBiSearch = false;
        bool reuseCachedLow = cachedBiLowValid;
        if (bestScore >= half(0.065)) {
            half bestBiLow = cachedBiLowValid ? cachedBiLowErr : half(1.0);
            float2 bestBiCand = (abs(bestV.x) >= 0.25f || abs(bestV.y) >= 0.25f) ? bestV : float2(0.0f);
            if (!cachedBiLowValid && (abs(bestV.x) >= 0.25f || abs(bestV.y) >= 0.25f)) {
                half e0, y0, c0, l0;
                if (bilateralPatchEval(
                    lowA, lowAChroma, lowB, lowBChroma, uv, bestDUV, t, lowStep, motionOOBGuard,
                    e0, y0, c0, l0)) {
                    bestBiLow = e0;
                }
            }
            float2 seenV[7];
            int seenCount = 0;
            if (abs(bestV.x) >= 0.25f || abs(bestV.y) >= 0.25f) {
                seenV[seenCount++] = bestV;
            }
            for (int p = 0; p < 7; ++p) {
                half2 rV;
                float2 fV;
                if (p == 0) { rV = centerRaw; fV = centerV; }
                else if (p < 6) {
                    rV = motion.sample(nearestSampler, mvUV + probeOffsets[p] * gridStep).rg;
                    fV = float2(rV);
                } else if (PG_SELECT_HAS_FORWARD) {
                    rV = centerFwdRaw; fV = centerFwdV;
                } else { continue; }
                if (!isFiniteMotion(rV, fV, safeFinite)) continue;
                float mag = length(fV);
                if (mag < 2.0f || mag > 56.0f) continue;
                bool dup = false;
                for (int s = 0; s < seenCount; ++s) {
                    if (abs(fV.x - seenV[s].x) < 0.25f && abs(fV.y - seenV[s].y) < 0.25f) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (seenCount < 7) seenV[seenCount++] = fV;
                half eP, yP, cP, lP;
                if (bilateralPatchEval(
                    lowA, lowAChroma, lowB, lowBChroma, uv, fV * motionScale.xy, t, lowStep, motionOOBGuard,
                    eP, yP, cP, lP) && eP < bestBiLow - half(0.010)) {
                    bestBiLow = eP;
                    bestBiCand = fV;
                    usedBiSearch = true;
                    if (bestBiLow < half(0.010)) break;
                }
            }
            if (usedBiSearch && bestBiLow < half(0.020)) {
                float2 rv = bestBiCand;
                (void)lkStep(lowA, lowB, uv, motionScale.xy, t, motionOOBGuard, 1.5f, rv);
                (void)lkStep(fullA, fullB, uv, motionScale.xy, t, motionOOBGuard, 2.0f, rv);
                float2 dTot = rv - bestBiCand;
                if (length(dTot) > 2.25f) rv = bestBiCand + normalize(dTot) * 2.25f;
                candV = rv;
                candDUV = rv * motionScale.xy;
                reuseCachedLow = false;
            } else {
                usedBiSearch = false;
            }
        }
        float candMag = length(candV);
        if (candMag >= 0.25f && candMag <= 56.0f) {
            float2 candUVA = uv + t * candDUV;
            float2 candUVB = uv - (1.0f - t) * candDUV;
            bool inSafeBounds = !motionOOBGuard
                || (all(candUVA >= lowStep) && all(candUVA <= 1.0f - lowStep)
                    && all(candUVB >= lowStep) && all(candUVB <= 1.0f - lowStep));
            if (inSafeBounds) {
                float cohTol = max(3.5f, 0.30f * candMag);
                bool mvCoherent = !usedBiSearch && fbBwdValidOK;
                if (!mvCoherent) {
                    half2 rawBA = motion.sample(nearestSampler, candUVB * mvUVScale).rg;
                    float2 vBA = float2(rawBA);
                    mvCoherent = isFiniteMotion(rawBA, vBA, safeFinite) && length(vBA - candV) <= cohTol;
                }
                if (!mvCoherent && usedBiSearch) {
                    int support = 0;
                    for (int p = 0; p < 6; ++p) {
                        half2 rN = (p == 0) ? centerRaw : motion.sample(nearestSampler, mvUV + probeOffsets[p] * gridStep).rg;
                        float2 fN = float2(rN);
                        if (isFiniteMotion(rN, fN, safeFinite) && length(fN - candV) <= cohTol) {
                            support += 1;
                        }
                    }
                    mvCoherent = support >= 2;
                }
                if (mvCoherent) {
                    half eBi = cachedBiLowErr, biY = cachedBiLowY, biCon = cachedBiLowCon, biLap = cachedBiLowLap;
                    bool evalOK = reuseCachedLow || bilateralPatchEval(
                        lowA, lowAChroma, lowB, lowBChroma, uv, candDUV, t, lowStep, motionOOBGuard,
                        eBi, biY, biCon, biLap);
                    if (evalOK && eBi < half(0.024)) {
                        half midY0 = saturate(nv12Luma(m0));
                        half midY1 = saturate(nv12Luma(m1));
                        half midY2 = saturate(nv12Luma(m2));
                        half midY3 = saturate(nv12Luma(m3));
                        half midY4 = saturate(nv12Luma(m4));
                        half midCon = max(max(midY0, max(midY1, midY2)), max(midY3, midY4))
                            - min(min(midY0, min(midY1, midY2)), min(midY3, midY4));
                        half midLap = abs(fma(half(4.0), midY0, -(midY1 + midY2 + midY3 + midY4)));
                        half wStroke = smoothstep(half(0.014), half(0.044), biLap - midLap)
                            * smoothstep(half(0.026), half(0.065), biLap);
                        half wCon = smoothstep(half(0.032), half(0.088), biCon - midCon)
                            * smoothstep(half(0.10), half(0.22), biCon);
                        half trigger = usedBiSearch
                            ? (max(wStroke, wCon) * smoothstep(half(0.10), half(0.18), biCon))
                            : max(wStroke, wCon);
                        if (trigger > half(0.15)) {
                            half2 cEnd0 = abs(lowAChroma.sample(linearSampler, candUVA).rg
                                            - lowBChroma.sample(linearSampler, candUVB).rg);
                            half2 cEnd1 = abs(lowAChroma.sample(linearSampler, candUVA + float2(lowStep.x, 0.0f)).rg
                                            - lowBChroma.sample(linearSampler, candUVB + float2(lowStep.x, 0.0f)).rg);
                            half2 cEnd2 = abs(lowAChroma.sample(linearSampler, candUVA + float2(0.0f, lowStep.y)).rg
                                            - lowBChroma.sample(linearSampler, candUVB + float2(0.0f, lowStep.y)).rg);
                            half2 cEndAvg = (cEnd0 + cEnd1 + cEnd2) * half(255.0 / (224.0 * 3.0));
                            half totalBiErr = max(eBi, max(cEndAvg.x, cEndAvg.y));
                            half rescueW = reverseSmoothstep(half(0.024), half(0.008), totalBiErr) * trigger;
                            if (rescueW > max(half(0.15), min(wA, wB) * half(0.85))) {
                                bool onStaticHUDStroke;
                                if (PG_SELECT_USE_ANCHOR_MAP) {
                                    onStaticHUDStroke = ((hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid)) & 1u) != 0u;
                                } else {
                                    half cAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                                    half cBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                                    onStaticHUDStroke = abs(cAY - cBY) < half(0.015)
                                        && hasStaticContrastAnchor(
                                            lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, chromaStaticAnchor);
                                }
                                if (!onStaticHUDStroke) {
                                    bilateralRescued = true;
                                    bestV = candV;
                                    bestDUV = candDUV;
                                    finalUVA = candUVA;
                                    finalUVB = candUVB;
                                    wA = rescueW;
                                    wB = rescueW;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if (PG_SELECT_SAMPLE_MID && bilateralFlowRescue && !hudDisoccluded) {
        float motionWidth = 1.0f / max(motionScale.x, 1e-6f);
        float scaleFactor = motionWidth / 1920.0f;
        float maxRescueMag = 36.0f * scaleFactor;
        float maxFastRescueMag = fastPanRescue96 ? (96.0f * scaleFactor) : maxRescueMag;
        float fastCenterThresh = 48.0f * scaleFactor;
        float minFastCenterMag = 7.5f * scaleFactor;
        float centerMag = centerFinite ? length(centerV) : 0.0f;
        half midY = saturate(nv12Luma(m0));
        bool chromaEnabled = PG_SELECT_CHROMATIC_RESCUE;
        bool useChroma = chromaEnabled;
        half2 midC = half2(128.0h / 255.0h);
        bool midCSampled = false;
        if (useChroma) {
            // Fast pre-check using centerV (preserving static self-overlap detection).
            float2 delta = centerFinite && centerMag <= maxRescueMag ? centerV * motionScale.xy : float2(0.0f);
            float2 a = uv + t * delta, b = uv - (1.0f - t) * delta;
            half ya = saturate(nv12Luma(lowA.sample(linearSampler, a).r));
            half yb = saturate(nv12Luma(lowB.sample(linearSampler, b).r));
            half loss = min(ya, yb) - midY;
            useChroma = loss > half(0.0);
            if (useChroma) {
                midC = lowMidChroma.sample(linearSampler, uv).rg;
                midCSampled = true;
                half2 ca = lowAChroma.sample(linearSampler, a).rg;
                half2 cb = lowBChroma.sample(linearSampler, b).rg;
                half2 neutral = half2(128.0h / 255.0h);
                useChroma = min(rescueChromaDistance(ca, neutral), rescueChromaDistance(cb, neutral)) >= half(0.030)
                    && min(rescueChromaDistance(ca, midC), rescueChromaDistance(cb, midC)) >= half(0.030)
                    && rescueChromaDistance(ca, cb) < half(0.014);
                const float2 offsets[4] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
                // The midpoint can lose a whole surface. Reject fill that
                // continues into the surrounding area in either source.
                if (useChroma) {
                    for (int i = 0; i < 4; ++i) {
                        float2 offset = offsets[i] * (20.0f * lowStep);
                        half2 edgeA = lowAChroma.sample(linearSampler, a + offset).rg;
                        half2 edgeB = lowBChroma.sample(linearSampler, b + offset).rg;
                        if (min(rescueChromaDistance(ca, edgeA), rescueChromaDistance(cb, edgeB)) < half(0.030)) {
                            useChroma = false;
                            break;
                        }
                    }
                } else if (centerFinite && centerMag <= maxRescueMag && loss >= half(0.18)) {
                    // Recover a bright stroke only with matching nearby fill in both frames.
                    for (int i = 0; i < 4; ++i) {
                        float2 offset = offsets[i] * 3.0f * lowStep;
                        half2 fillA = lowAChroma.sample(linearSampler, a + offset).rg;
                        half2 fillB = lowBChroma.sample(linearSampler, b + offset).rg;
                        if (rescueChromaDistance(fillA, neutral) >= half(0.030)
                            && rescueChromaDistance(fillA, midC) >= half(0.030)
                            && rescueChromaDistance(fillA, fillB) < half(0.014)) {
                            useChroma = true;
                            break;
                        }
                    }
                }
            }
        }
        bool allowStaticSelfOverlap = false;
        bool allowMovingOverFlat = false;
        if (lowStatic && (useChroma || (centerFinite && centerMag >= 1.5f * scaleFactor && centerMag <= maxRescueMag))) {
            half la0 = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
            half2 ca0 = lowAChroma.sample(linearSampler, uv).rg;
            if (chromaEnabled && !midCSampled) {
                midC = lowMidChroma.sample(linearSampler, uv).rg;
                midCSampled = true;
            }
            half cCollapse = max(abs(ca0.x - midC.x), abs(ca0.y - midC.y)) * half(255.0 / 224.0);
            half aSat = max(abs(ca0.x - half(128.0 / 255.0)), abs(ca0.y - half(128.0 / 255.0))) * half(255.0 / 224.0);
            bool hasMovingCenter = centerFinite && centerMag >= 1.5f * scaleFactor && centerMag <= maxRescueMag;
            bool lumaCollapsed = hasMovingCenter && (abs(la0 - midY) >= half(0.06));
            bool chromaCollapsed = (aSat >= half(0.032))
                && ((cCollapse >= half(0.026)) || (abs(la0 - midY) >= half(0.07)));
            allowMovingOverFlat = hasMovingCenter
                && (!PG_SELECT_USE_ANCHOR_MAP || ((hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid)) & 8u) == 0u);
            allowStaticSelfOverlap = lumaCollapsed || (useChroma && chromaCollapsed) || allowMovingOverFlat;
        }
        if (!lowStatic || allowStaticSelfOverlap) {
        bool centerFwdFinite = PG_SELECT_HAS_FORWARD && isFiniteMotion(centerFwdRaw, centerFwdV, safeFinite);
        float cfwdMag = centerFwdFinite ? length(centerFwdV) : 0.0f;
        // Decouple finer 1056p backward centerV from coarse 540p forward ME so a fast passing background
        // straddling a 32x32 forward block does not suppress rescue on a genuinely slow foreground icon.
        bool fastBwdCenter = centerMag > fastCenterThresh;
        bool fastCenter = fastBwdCenter || (cfwdMag > fastCenterThresh);
        bool rejectSlow = fastBwdCenter;
        bool relaxStatic = (useChroma || allowMovingOverFlat) && allowStaticSelfOverlap;
        float2 localCands[7];
        int localCount = 0;
        bool hasSlowCenter = centerMag < 0.5f;
        const float2 cardOffsets[7] = {
            float2(0.0f, 0.0f),
            float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
            float2(0.0f, -1.0f), float2(0.0f, 1.0f),
            float2(sx, sy), float2(-sx, sy)
        };
        for (int p = 0; p < 7; ++p) {
            half2 rV = (p == 0) ? centerRaw : motion.sample(nearestSampler, mvUV + cardOffsets[p] * gridStep).rg;
            float2 fv = (p == 0) ? centerV : float2(rV);
            if (!isFiniteMotion(rV, fv, safeFinite)) continue;
            float m = length(fv);
            if (m < 0.5f || m > maxFastRescueMag) continue;
            if (m > maxRescueMag) {
                if (!centerFwdFinite || length(fv - centerFwdV) > max(6.0f * scaleFactor, 0.25f * m)) continue;
            }
            bool dup = false;
            for (int q = 0; q < localCount; ++q) {
                if (abs(fv.x - localCands[q].x) < 0.25f && abs(fv.y - localCands[q].y) < 0.25f) {
                    dup = true;
                    break;
                }
            }
            if (!dup) { localCands[localCount++] = fv; }
        }
        if (localCount > 0) {
            // Multi-scale Laplacian Pyramid band energy on already-resident lowMid 5-tap stencil
            // (Burt & Adelson, IEEE Trans. Comm. 1983): zero extra texture fetches.
            half midY1 = saturate(nv12Luma(m1));
            half midY2 = saturate(nv12Luma(m2));
            half midY3 = saturate(nv12Luma(m3));
            half midY4 = saturate(nv12Luma(m4));
            half midCon = max(max(midY, max(midY1, midY2)), max(midY3, midY4))
                - min(min(midY, min(midY1, midY2)), min(midY3, midY4));
            half midLap = abs(fma(half(4.0), midY, -(midY1 + midY2 + midY3 + midY4)));
            bool onStaticHUDStroke;
            if (PG_SELECT_USE_ANCHOR_MAP) {
                uint aBits = hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid);
                // Persistent HUD (bit 3) always stays locked; transient 1-pair static anchor (bit 0) yields
                // only when a slow-moving self-overlapping icon collapsed in vtMid (allowStaticSelfOverlap).
                onStaticHUDStroke = ((aBits & 8u) != 0u) || (((aBits & 1u) != 0u) && !relaxStatic);
            } else {
                half cAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                half cBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                onStaticHUDStroke = !relaxStatic && abs(cAY - cBY) < half(0.015)
                    && hasStaticContrastAnchor(
                        lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, chromaStaticAnchor);
            }
            half statErr = half(1.0), statBiY = half(0.0), statCon = half(0.0), statLap = half(0.0);
            half2 statBiC = midC;
            if (!onStaticHUDStroke) {
                bilateralPatchEvalChroma(
                    lowA, lowAChroma, lowB, lowBChroma, uv, float2(0.0f), t, lowStep, false,
                    statErr, statBiY, statBiC, statCon, statLap);
            }
            // A stationary HUD edge can share the background motion vector.
            // Only a flat fill (no local static stroke) justifies overriding a matching static patch.
            bool flatStaticFill = statCon < half(0.018) && statLap < half(0.022);
            bool keepStatic = relaxStatic
                ? (!flatStaticFill || (!allowMovingOverFlat && rescueChromaDistance(statBiC, half2(128.0h / 255.0h)) < half(0.030)))
                : hasSlowCenter;
            bool strictlyStatic = onStaticHUDStroke || (statErr < half(0.012) && keepStatic);
            if (!strictlyStatic) {
                if (chromaEnabled && !midCSampled) {
                    midC = lowMidChroma.sample(linearSampler, uv).rg;
                    midCSampled = true;
                }
                half statMidErr = abs(statBiY - midY);
                if (useChroma) statMidErr = max(statMidErr,
                    max(abs(statBiC.x - midC.x), abs(statBiC.y - midC.y)) * half(255.0 / 224.0));
                // Lazily fetch 20px-radius lowMidChroma neighbors only when a candidate shows bright
                // chromatic collapse, so non-chromatic pixels pay zero extra fetches while moving icons
                // whose centerV was polluted by background still get bounded chromatic rescue.
                half2 neighbors[4];
                bool neighborsLoaded = false;
                if (useChroma) {
                    float2 r = 20.0f * lowStep;
                    neighbors[0] = lowMidChroma.sample(linearSampler, uv + float2(r.x, 0.0f)).rg;
                    neighbors[1] = lowMidChroma.sample(linearSampler, uv - float2(r.x, 0.0f)).rg;
                    neighbors[2] = lowMidChroma.sample(linearSampler, uv + float2(0.0f, r.y)).rg;
                    neighbors[3] = lowMidChroma.sample(linearSampler, uv - float2(0.0f, r.y)).rg;
                    neighborsLoaded = true;
                }
                half2 bestBiC = midC;
                half bestBiScore = half(1e4);
                half bestBiErr = half(1.0);
                half bestBiCon = half(0.0);
                half bestBiLap = half(0.0);
                half bestBiMidErr = half(0.0);
                half bestBiMidChromaErr = half(0.0);
                half bestBiSat = half(0.0);
                bool bestBiChromaOK = false;
                float2 bestBiV = float2(0.0f);
                bool hasBiCand = false;
                for (int p = 0; p < localCount; ++p) {
                    float2 fv = localCands[p];
                    float m = length(fv);
                    if (rejectSlow && m < minFastCenterMag) continue;
                    // When only coarse 540p cfwdMag triggered fastCenter while 1056p centerV itself is slow,
                    // allow slow candidates ONLY if they match centerV (genuine slow moving foreground/icon).
                    if (fastCenter && !rejectSlow && m < minFastCenterMag
                        && (!centerFinite || length(fv - centerV) > 2.0f * scaleFactor)) {
                        continue;
                    }
                    float2 dUV = fv * motionScale.xy;
                    float2 uvB = uv - (1.0f - t) * dUV;
                    if (motionOOBGuard && !uvInBounds(uvB)) continue;
                    float2 mvUVB = uvB * mvUVScale;
                    half2 rawB = motion.sample(nearestSampler, mvUVB).rg;
                    float2 vAtB = float2(rawB);
                    float consistencyTol = max(5.0f * scaleFactor, 0.35f * m);
                    bool vAtBDirect = isFiniteMotion(rawB, vAtB, safeFinite)
                        && length(vAtB - fv) <= consistencyTol;
                    bool vAtBStraddle = false;
                    bool fastBand = m > maxRescueMag;
                    if (!vAtBDirect) {
                        if (fastBand) continue;
                        // A small icon straddling a 16x16 macroblock boundary in frame B can land on the
                        // minority-coverage side whose block MV is background. Probe adjacent cardinal
                        // macroblocks around uvB and enforce tight bilateral structural/chromatic match.
                        const float2 straddleOffs[4] = {
                            float2(-1.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, -1.0f), float2(0.0f, 1.0f)
                        };
                        for (int si = 0; si < 4; ++si) {
                            half2 rBs = motion.sample(nearestSampler, mvUVB + straddleOffs[si] * gridStep).rg;
                            float2 vBs = float2(rBs);
                            if (isFiniteMotion(rBs, vBs, safeFinite) && length(vBs - fv) <= consistencyTol) {
                                vAtBStraddle = true;
                                break;
                            }
                        }
                        if (!vAtBStraddle) continue;
                    }
                    // Scale-consistent forward-backward verification (Sundaram ECCV 2010; Meister AAAI 2018):
                    // 540p fwd uses 64x64@4K blocks (4x area of 1056p bwd), so small moving icons (<45px) often
                    // drop to ~0 or slow road flow in fwd. Keep strict veto on contradicting fast fwd flow;
                    // when fwd is small/zero, require tight 1056p bilateral match + structural/chromatic feature.
                    bool fwdMissedSmall = false;
                    if (centerFwdFinite && cfwdMag <= fastCenterThresh) {
                        float fbCenterTol = max(6.0f * scaleFactor, 0.45f * m);
                        if (length(fv - centerFwdV) > fbCenterTol) {
                            float2 uvA = uv + t * dUV;
                            if (motionOOBGuard && !uvInBounds(uvA)) continue;
                            half2 rawFA = forwardMotion.sample(nearestSampler, uvA * fwdMVUVScale).rg;
                            float2 vFA = -float2(rawFA) * fwdScale;
                            float fbATol = max(5.0f * scaleFactor, 0.35f * m);
                            bool vFAValid = isFiniteMotion(rawFA, vFA, safeFinite);
                            if (!vFAValid
                                || length(vFA) > fastCenterThresh
                                || length(fv - vFA) > fbATol) {
                                if ((!vFAValid || length(vFA) < 10.0f * scaleFactor) && cfwdMag < 12.0f * scaleFactor) {
                                    fwdMissedSmall = true;
                                } else {
                                    continue;
                                }
                            }
                        }
                    }
                    half pErr = half(1.0), biY = half(0.0), pCon = half(0.0), pLap = half(0.0);
                    half2 biC = midC;
                    if (!bilateralPatchEvalChroma(
                        lowA, lowAChroma, lowB, lowBChroma, uv, dUV, t, lowStep, motionOOBGuard,
                        pErr, biY, biC, pCon, pLap)) {
                        continue;
                    }
                    half biMidYErr = abs(biY - midY);
                    half biMidCErr = max(abs(biC.x - midC.x), abs(biC.y - midC.y)) * half(255.0 / 224.0);
                    half biSat = max(abs(biC.x - half(128.0 / 255.0)), abs(biC.y - half(128.0 / 255.0)))
                        * half(255.0 / 224.0);
                    bool candChromaOK = false;
                    if (chromaEnabled && (biY > midY) && (biSat >= half(0.032)) && (pErr < half(0.014))
                        && ((biMidCErr >= half(0.022)) || (biMidYErr >= half(0.065)))) {
                        if (!neighborsLoaded) {
                            float2 r = 20.0f * lowStep;
                            neighbors[0] = lowMidChroma.sample(linearSampler, uv + float2(r.x, 0.0f)).rg;
                            neighbors[1] = lowMidChroma.sample(linearSampler, uv - float2(r.x, 0.0f)).rg;
                            neighbors[2] = lowMidChroma.sample(linearSampler, uv + float2(0.0f, r.y)).rg;
                            neighbors[3] = lowMidChroma.sample(linearSampler, uv - float2(0.0f, r.y)).rg;
                            neighborsLoaded = true;
                        }
                        if (surfaceChromaGap(biC, neighbors) >= half(0.030)) {
                            // Verify bounded small icon (reject large continuous vehicle surfaces in A/B).
                            float2 aPt = uv + t * dUV, bPt = uv - (1.0f - t) * dUV;
                            const float2 cOff[4] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
                            bool bounded = true;
                            for (int ci = 0; ci < 4; ++ci) {
                                float2 co = cOff[ci] * (20.0f * lowStep);
                                half2 eA = lowAChroma.sample(linearSampler, aPt + co).rg;
                                half2 eB = lowBChroma.sample(linearSampler, bPt + co).rg;
                                if (min(rescueChromaDistance(biC, eA), rescueChromaDistance(biC, eB)) < half(0.030)) {
                                    bounded = false;
                                    break;
                                }
                            }
                            candChromaOK = bounded;
                        }
                    }
                    bool strongChromaCollapse = candChromaOK && (pErr < half(0.012))
                        && ((biMidCErr >= half(0.024)) || (biMidYErr >= half(0.070)));
                    if ((fwdMissedSmall || vAtBStraddle)
                        && !(pErr < half(0.015) && (pCon >= half(0.14) || pLap >= half(0.045) || strongChromaCollapse))) {
                        continue;
                    }
                    if (fastBand) {
                        if (pErr >= half(0.018) || (pCon < half(0.14) && pLap < half(0.045))) continue;
                    }
                    if (fastCenter && pCon < half(0.18) && !strongChromaCollapse && !fastBand) continue;
                    if (m > 18.0f * scaleFactor && pCon < half(0.14) && !strongChromaCollapse) {
                        float2 uvA = uv + t * dUV;
                        if (motionOOBGuard && !uvInBounds(uvA)) continue;
                        half2 rawA = motion.sample(nearestSampler, uvA * mvUVScale).rg;
                        float2 vAtA = float2(rawA);
                        if (!isFiniteMotion(rawA, vAtA, safeFinite)
                            || length(vAtA - fv) > consistencyTol) {
                            continue;
                        }
                    }
                    bool movingStrokeOverFlat = allowMovingOverFlat && flatStaticFill && pErr < half(0.014)
                        && (pCon >= half(0.14) || pLap >= half(0.045));
                    bool preferStatic = (useChroma || candChromaOK) ? statMidErr < half(0.055)
                        : !(biMidYErr + half(0.06) < statMidErr);
                    if (!movingStrokeOverFlat && preferStatic && statErr < half(0.015) && statErr < pErr + half(0.005)) {
                        continue;
                    }
                    half sc = pErr + half(0.12) * biMidYErr;
                    if (sc < bestBiScore) {
                        bestBiScore = sc;
                        bestBiErr = pErr;
                        bestBiCon = pCon;
                        bestBiLap = pLap;
                        bestBiMidErr = biMidYErr;
                        bestBiMidChromaErr = biMidCErr;
                        bestBiSat = biSat;
                        bestBiChromaOK = candChromaOK;
                        bestBiC = biC;
                        bestBiV = fv;
                        hasBiCand = true;
                    }
                }
                if (hasBiCand && bestBiErr > half(0.008)) {
                    const float diamondSteps[3] = { 2.0f, 1.0f, 0.5f };
                    const float2 diamondDirs[4] = {
                        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f)
                    };
                    for (int s = 0; s < 3; ++s) {
                        float stepPx = diamondSteps[s] * scaleFactor;
                        float2 baseV = bestBiV;
                        for (int d = 0; d < 4; ++d) {
                            float2 tv = baseV + diamondDirs[d] * stepPx;
                            float tm = length(tv);
                            float curMaxMag = length(bestBiV) > maxRescueMag ? maxFastRescueMag : maxRescueMag;
                            if (tm < 0.25f * scaleFactor || tm > curMaxMag) continue;
                            if (rejectSlow && tm < minFastCenterMag) continue;
                            float2 dUV = tv * motionScale.xy;
                            half pErr = half(1.0), biY = half(0.0), pCon = half(0.0), pLap = half(0.0);
                            half2 biC = midC;
                            if (!bilateralPatchEvalChroma(
                                lowA, lowAChroma, lowB, lowBChroma, uv, dUV, t, lowStep, motionOOBGuard,
                                pErr, biY, biC, pCon, pLap)) {
                                continue;
                            }
                            half biMidYErr = abs(biY - midY);
                            half biMidCErr = max(abs(biC.x - midC.x), abs(biC.y - midC.y)) * half(255.0 / 224.0);
                            half biSat = max(abs(biC.x - half(128.0 / 255.0)), abs(biC.y - half(128.0 / 255.0)))
                                * half(255.0 / 224.0);
                            bool strongC = bestBiChromaOK && neighborsLoaded && (biY > midY)
                                && (biSat >= half(0.032)) && (pErr < half(0.012))
                                && ((biMidCErr >= half(0.024)) || (biMidYErr >= half(0.070)))
                                && surfaceChromaGap(biC, neighbors) >= half(0.030);
                            if (fastCenter && pCon < half(0.18) && !strongC && tm <= maxRescueMag) continue;
                            if (tm > maxRescueMag && (pErr >= half(0.018) || (pCon < half(0.14) && pLap < half(0.045)))) continue;
                            bool movOverFlat = allowMovingOverFlat && flatStaticFill && pErr < half(0.014)
                                && (pCon >= half(0.14) || pLap >= half(0.045));
                            bool preferStatic = (useChroma || bestBiChromaOK) ? statMidErr < half(0.055)
                                : !(biMidYErr + half(0.06) < statMidErr);
                            if (!movOverFlat && preferStatic && statErr < half(0.015) && statErr < pErr + half(0.005)) {
                                continue;
                            }
                            half sc = pErr + half(0.08) * biMidYErr;
                            if (sc < bestBiScore) {
                                bestBiScore = sc;
                                bestBiErr = pErr;
                                bestBiCon = pCon;
                                bestBiLap = pLap;
                                bestBiMidErr = biMidYErr;
                                bestBiMidChromaErr = biMidCErr;
                                bestBiSat = biSat;
                                bestBiC = biC;
                                bestBiV = tv;
                            }
                        }
                        if (bestBiErr <= half(0.008)) break;
                    }
                }
                if (hasBiCand && length(bestBiV) >= 0.25f * scaleFactor && bestBiErr < half(0.036)) {
                    // Smooth multi-scale sharpness-collapse weight (Burt & Adelson 1983) plus chromatic
                    // collapse weight: replaces 720p VT where Laplacian/contrast OR saturated colored
                    // moving icon fill genuinely collapsed, keeping achromatic organic contours intact.
                    half wLap = smoothstep(half(0.015), half(0.045), bestBiLap - midLap)
                        * smoothstep(half(0.025), half(0.060), bestBiLap);
                    half wCon = smoothstep(half(0.035), half(0.090), bestBiCon - midCon)
                        * smoothstep(half(0.11), half(0.22), bestBiCon);
                    half wInt = rejectSlow ? half(0.0)
                        : smoothstep(half(0.06), half(0.12), bestBiMidErr)
                            * reverseSmoothstep(half(0.025), half(0.010), midCon)
                            * reverseSmoothstep(half(0.012), half(0.005), bestBiErr);
                    half wChroma = half(0.0);
                    if (bestBiChromaOK && neighborsLoaded) {
                        half chromaTrig = max(
                            smoothstep(half(0.022), half(0.044), bestBiMidChromaErr),
                            smoothstep(half(0.065), half(0.125), bestBiMidErr));
                        wChroma = chromaTrig
                            * smoothstep(half(0.030), half(0.044), bestBiSat)
                            * reverseSmoothstep(half(0.014), half(0.005), bestBiErr)
                            * smoothstep(half(0.018), half(0.036), surfaceChromaGap(bestBiC, neighbors));
                    }
                    half wCollapse = max(max(wLap, wCon), max(wInt, wChroma));
                    half rescueW = reverseSmoothstep(half(0.036), half(0.014), bestBiErr) * wCollapse;
                    if (rescueW > half(0.05)) {
                        bilateralRescued = true;
                        bestV = bestBiV;
                        bestDUV = bestBiV * motionScale.xy;
                        finalUVA = uv + t * bestDUV;
                        finalUVB = uv - (1.0f - t) * bestDUV;
                        wA = rescueW;
                        wB = rescueW;
                    }
                }
            }
        }
        }
    }
    float2 clampedDUV = clamp(bestDUV, float2(-2.0f), float2(2.0f));
    half packedW = bilateralRescued ? (wB + half(4.0)) : (hudDisoccluded ? (wB + half(2.0)) : wB);
    half packedZ = lowStatic ? (wA + half(2.0)) : wA;
    if (PG_SELECT_USE_ANCHOR_MAP && preVTActive) {
        if (((hasCachedAnchorBits ? cachedAnchorBits : PG_READ_ANCHOR_BITS(gid)) & 0xf0u) != 0u) {
            packedZ += half(4.0);
        }
    }
    detailOut.write(
        half4(half(clampedDUV.x), half(clampedDUV.y), packedZ, packedW),
        gid);
#undef PG_READ_ANCHOR_BITS
