#include "HybridCommon.h"
constant bool nv12 [[function_constant(0)]];
constant bool hasMotion [[function_constant(1)]];
constant bool hasForwardMotion [[function_constant(2)]];
constant bool exactTwoX [[function_constant(3)]];
constant bool sampleMid [[function_constant(4)]];
constant uint selectSpecFlags [[function_constant(6)]];
constant bool selectSpecRestoreStatic [[function_constant(7)]];
constant bool selectUseAnchorMap [[function_constant(8)]];
constant bool hybridChromaticRescue [[function_constant(10)]];
constant bool hybridComputeFastPath [[function_constant(11)]];
constant bool hybridChromaticRescueActive = sampleMid &&
    (is_function_constant_defined(hybridChromaticRescue) ? hybridChromaticRescue : false);
static inline half3 sourceColor(texture2d<half, access::sample> image, texture2d<half, access::sample> chroma,
                         float2 uv, float2 offset, uint hdrMode = 0u) {
    half3 value = image.sample(linearSampler, uv).rgb;
    if (!nv12) return value;
    return nv12Color(value.r, chroma.sample(linearSampler, uv + offset).rg, hdrMode);
}
static inline half casLuma(half rawY, uint hdrMode) {
    half y = saturate(nv12Luma(rawY));
    if (hdrMode == 0u || hdrMode == 3u) return y;
    half t = saturate(y * half(1.0 / 0.08));
    half yAnchored = y * mix(half(0.25), half(1.0), t);
    return saturate(powr(yAnchored, half(1.10)));
}
// Four bilinear taps per output texel; covers both the 0.5 (4K) and 0.75 (1440p) scales.
kernel void shrinkLuma(texture2d<half, access::sample> source [[texture(0)]],
                       texture2d<half, access::write> output [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    float2 size = float2(output.get_width(), output.get_height());
    float2 uv = (float2(gid) + 0.5f) / size;
    float2 o = 0.25f / size;
    half value = (source.sample(linearSampler, uv + float2(-o.x, -o.y)).r
                + source.sample(linearSampler, uv + float2(o.x, -o.y)).r
                + source.sample(linearSampler, uv + float2(-o.x, o.y)).r
                + source.sample(linearSampler, uv + float2(o.x, o.y)).r) * half(0.25);
    output.write(half4(value), gid);
}
kernel void shrinkChroma(texture2d<half, access::sample> source [[texture(0)]],
                         texture2d<half, access::write> output [[texture(1)]],
                         constant float2 &offset [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    float2 size = float2(output.get_width(), output.get_height());
    float2 uv = (float2(gid) + 0.5f) / size + offset;
    float2 o = 0.25f / size;
    half2 value = (source.sample(linearSampler, uv + float2(-o.x, -o.y)).rg
                 + source.sample(linearSampler, uv + float2(o.x, -o.y)).rg
                 + source.sample(linearSampler, uv + float2(-o.x, o.y)).rg
                 + source.sample(linearSampler, uv + float2(o.x, o.y)).rg) * half(0.5) * half(0.5);
    output.write(half4(value, half(0.0), half(0.0)), gid);
}
static inline half nativeStaticLocalContrastNV12(
    texture2d<half, access::sample> a,
    texture2d<half, access::sample> aChroma,
    texture2d<half, access::sample> b,
    texture2d<half, access::sample> bChroma,
    float2 uv,
    float2 stepPx,
    float4 chromaOffsets,
    half centerY,
    bool chromaStaticAnchor = false,
    int minStaticCount = 2
) {
    const float2 dirs[8] = {
        float2(2.0f, 0.0f), float2(-2.0f, 0.0f), float2(0.0f, 2.0f), float2(0.0f, -2.0f),
        float2(4.0f, 0.0f), float2(-4.0f, 0.0f), float2(0.0f, 4.0f), float2(0.0f, -4.0f)
    };
    half minY = centerY;
    half maxY = centerY;
    bool centerChromaStatic = false;
    half2 minC = half2(half(0.5));
    half2 maxC = half2(half(0.5));
    half3 minRGB = half3(half(0.0));
    half3 maxRGB = half3(half(0.0));
    if (chromaStaticAnchor) {
        half2 ca0 = aChroma.sample(linearSampler, uv + chromaOffsets.xy).rg;
        half2 cb0 = bChroma.sample(linearSampler, uv + chromaOffsets.zw).rg;
        half2 dC0 = abs(ca0 - cb0) * half(255.0 / 224.0);
        centerChromaStatic = max(dC0.x, dC0.y) < half(0.018);
        half2 cm0 = half(0.5) * (ca0 + cb0);
        minC = cm0;
        maxC = cm0;
        half y0 = nv12Luma(centerY);
        half2 c0 = fma(cm0, half(255.0 / 224.0), half(-128.0 / 224.0));
        half3 rgb0 = half3(
            fma(half(1.4746), c0.y, y0),
            fma(half(-0.57135), c0.y, fma(half(-0.16455), c0.x, y0)),
            fma(half(1.8814), c0.x, y0));
        minRGB = rgb0;
        maxRGB = rgb0;
    }
    int staticCount = 0;
    for (int i = 0; i < 8; ++i) {
        float2 p = uv + dirs[i] * stepPx;
        half ya = a.sample(nearestSampler, p).r;
        half yb = b.sample(nearestSampler, p).r;
        if (abs(ya - yb) * half(255.0 / 219.0) < half(0.018)) {
            half ym = half(0.5) * (ya + yb);
            minY = min(minY, ym);
            maxY = max(maxY, ym);
            if (chromaStaticAnchor && centerChromaStatic) {
                half2 ca = aChroma.sample(linearSampler, p + chromaOffsets.xy).rg;
                half2 cb = bChroma.sample(linearSampler, p + chromaOffsets.zw).rg;
                half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                if (max(dcp.x, dcp.y) < half(0.018)) {
                    half2 cm = half(0.5) * (ca + cb);
                    minC = min(minC, cm);
                    maxC = max(maxC, cm);
                    half yN = nv12Luma(ym);
                    half2 cN = fma(cm, half(255.0 / 224.0), half(-128.0 / 224.0));
                    half3 rgbN = half3(
                        fma(half(1.4746), cN.y, yN),
                        fma(half(-0.57135), cN.y, fma(half(-0.16455), cN.x, yN)),
                        fma(half(1.8814), cN.x, yN));
                    minRGB = min(minRGB, rgbN);
                    maxRGB = max(maxRGB, rgbN);
                }
            }
            staticCount += 1;
        }
    }
    if (staticCount < minStaticCount) return half(0.0);
    half lumaSpan = (maxY - minY) * half(255.0 / 219.0);
    if (!chromaStaticAnchor || !centerChromaStatic) return lumaSpan;
    half2 chromaSpan = (maxC - minC) * half(255.0 / 224.0);
    if (max(chromaSpan.x, chromaSpan.y) < half(0.035)) return lumaSpan;
    half3 rgbSpan = maxRGB - minRGB;
    return max(lumaSpan, max(rgbSpan.x, max(rgbSpan.y, rgbSpan.z)));
}
// Precomputes per-pixel static HUD contrast anchors once per downscaled frame (`rgba8Unorm` / `r8Unorm`:
// .r bits 0..3 = luma/any/chroma static contrast anchor + multi-frame persistent HUD stripped by Pre-VT;
// when Pre-VT runs, `stampPorterDuffAnchor` additionally packs .r bit 4 = Porter-Duff translucent/border
// valid, .r bits 5..7 = 3-bit transmittance m = 1 - alpha (or bit 5 = 32u with bit 4 == 0 for native-4K
// static thin-border lock fallback inside dilatedMask), and .gba = 0.5 * (cleanA + cleanB)),
// eliminating up to 14x redundant ray-marches per pixel inside `selectMotion` (-41% GPU time, bit-exact).
kernel void buildStaticAnchorMap(
    texture2d<half, access::sample> lowA [[texture(0)]],
    texture2d<half, access::sample> lowAChroma [[texture(1)]],
    texture2d<half, access::sample> lowB [[texture(2)]],
    texture2d<half, access::sample> lowBChroma [[texture(3)]],
    texture2d<half, access::write> anchorOut [[texture(4)]],
    texture2d<half, access::sample> prevPersist [[texture(5)]],
    constant uint &persistMinAge [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = anchorOut.get_width(), h = anchorOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    half rawA = lowA.read(gid).r;
    half rawB = lowB.read(gid).r;
    half cA = saturate(nv12Luma(rawA));
    half cB = saturate(nv12Luma(rawB));
    uint bits = 0u;
    if (abs(cA - cB) < half(0.015)) {
        float2 lowStep = 1.0f / float2(w, h);
        float2 uv = (float2(gid) + 0.5f) * lowStep;
        uint kind = staticContrastAnchorKind(lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, true);
        if (kind != 0u) {
            bits = 1u | (kind == 2u ? 4u : 0u);
            half dY = abs(rawA - rawB) * half(255.0 / 219.0);
            if (dY < half(0.014)) {
                half2 dC = abs(lowAChroma.sample(linearSampler, uv).rg - lowBChroma.sample(linearSampler, uv).rg)
                    * half(255.0 / 224.0);
                if (max(dC.x, dC.y) < half(0.014)) {
                    bits |= 2u;
                    if (persistMinAge < 256u) {
                        uint age = uint(fma(float(prevPersist.sample(nearestSampler, uv).r), 255.0f, 0.5f));
                        if (age >= persistMinAge) bits |= 8u;
                    }
                }
            }
        }
    }
    anchorOut.write(half4(half(bits) * half(1.0 / 255.0), half(0.0), half(0.0), half(0.0)), gid);
}
// Evaluates bidirectional motion-vector candidates, edge-aware patch mismatch, forward-backward
// occlusion consistency, and low-frequency static candidacy once per downscaled pixel (1/4 the
// threads of 4K), packing (bestDUV.x, bestDUV.y, lowStatic ? wA + 2 : wA, wB) for full-res merge.
kernel void selectMotion(texture2d<half, access::sample> lowA [[texture(0)]],
                         texture2d<half, access::sample> lowAChroma [[texture(1)]],
                         texture2d<half, access::sample> lowB [[texture(2)]],
                         texture2d<half, access::sample> lowBChroma [[texture(3)]],
                         texture2d<half, access::sample> lowMid [[texture(4)]],
                         texture2d<half, access::sample> motion [[texture(5)]],
                         texture2d<half, access::write> detailOut [[texture(6)]],
                         texture2d<half, access::sample> forwardMotion [[texture(7), function_constant(hasForwardMotion)]],
                         texture2d<half, access::sample> fullA [[texture(8)]],
                         texture2d<half, access::sample> fullB [[texture(9)]],
                         texture2d<half, access::read> anchorMap [[texture(10), function_constant(selectUseAnchorMap)]],
                         texture2d<half, access::sample> lowMidChroma [[texture(11), function_constant(hybridChromaticRescueActive)]],
                         constant float4 &weights [[buffer(0)]],
                         constant float4 &motionScale [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
#define PG_SELECT_HAS_FORWARD hasForwardMotion
#define PG_SELECT_SAMPLE_MID sampleMid
#define PG_SELECT_CHROMATIC_RESCUE hybridChromaticRescueActive
#define PG_SELECT_HAS_ANCHOR_PARAM 1
#define PG_SELECT_USE_ANCHOR_MAP selectUseAnchorMap
#define PG_SELECT_FLAGS selectSpecFlags
#define PG_SELECT_RESTORE_STATIC selectSpecRestoreStatic
#define PG_SELECT_COMPUTE_FASTPATH hybridComputeFastPath
#include "HybridSelectMotion.h"
#undef PG_SELECT_HAS_FORWARD
#undef PG_SELECT_SAMPLE_MID
#undef PG_SELECT_CHROMATIC_RESCUE
#undef PG_SELECT_HAS_ANCHOR_PARAM
#undef PG_SELECT_USE_ANCHOR_MAP
#undef PG_SELECT_FLAGS
#undef PG_SELECT_RESTORE_STATIC
#undef PG_SELECT_COMPUTE_FASTPATH
}
// A pixel that is unchanged in both native sources and in their blurred downscaled copies keeps the
// native value; elsewhere VT's midpoint is upscaled with Catmull-Rom, with optional motion-guided
// native high-frequency detail transfer and overshoot-clamped adaptive sharpening.
// Neutralizes Apple VTLowLatencyFrameInterpolation's vertical clamp-to-zero border padding on non-16-aligned
// 420v heights (e.g. 1920x1080), where out-of-bounds vertical taps scale raw NV12 (Y, Cb, Cr) by s in (0, 1).
static inline half vtVerticalBorderGuardChroma(
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowBChroma,
    uint lowH,
    float2 uv,
    float2 lowChromaOffset,
    half tHalf,
    thread half2 &midUV
) {
    if ((lowH & 15u) == 0u) return half(0.0);
    float lowEdgePx = min(uv.y, 1.0f - uv.y) * float(lowH);
    if (lowEdgePx >= 16.0f) return half(0.0);
    float inDir = uv.y < 0.5f ? 1.0f : -1.0f;
    float cStepY = 2.0f / float(lowH);
    float2 uvIn = clamp(uv + float2(0.0f, inDir * 2.0f * cStepY), float2(0.0f), float2(1.0f));
    half2 cA0 = lowAChroma.sample(linearSampler, uv + lowChromaOffset).rg;
    half2 cB0 = lowBChroma.sample(linearSampler, uv + lowChromaOffset).rg;
    half2 cA1 = lowAChroma.sample(linearSampler, uvIn + lowChromaOffset).rg;
    half2 cB1 = lowBChroma.sample(linearSampler, uvIn + lowChromaOffset).rg;
    half2 cFloor = min(min(cA0, cB0), min(cA1, cB1));
    half2 dropAbs = max(half2(0.0), cFloor - midUV);
    half minDropAbs = min(dropAbs.x, dropAbs.y);
    half2 ratio = midUV / max(cFloor, half2(0.06));
    half minDropFrac = min(half(1.0) - ratio.x, half(1.0) - ratio.y);
    half lockstepGate = half(1.0) - smoothstep(half(0.20), half(0.38), abs(ratio.x - ratio.y));
    half borderFade = half(1.0) - smoothstep(half(12.0), half(16.0), half(lowEdgePx));
    half dropGate = smoothstep(half(1.25 / 255.0), half(2.8 / 255.0), minDropAbs)
        * smoothstep(half(0.008), half(0.024), minDropFrac);
    half corruptW = dropGate * lockstepGate * borderFade;
    if (corruptW <= half(0.001)) return half(0.0);
    midUV = mix(midUV, mix(cA0, cB0, tHalf), corruptW);
    return corruptW;
}
static inline void vtVerticalBorderGuardLuma(
    texture2d<half, access::sample> lowA,
    texture2d<half, access::sample> lowB,
    uint lowH,
    float2 uv,
    half tHalf,
    half corruptW,
    thread half &midYNorm
) {
    if (corruptW <= half(0.001)) return;
    float inDir = uv.y < 0.5f ? 1.0f : -1.0f;
    float cStepY = 2.0f / float(lowH);
    float2 uvIn = clamp(uv + float2(0.0f, inDir * 2.0f * cStepY), float2(0.0f), float2(1.0f));
    half yA0 = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
    half yB0 = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
    half yA1 = saturate(nv12Luma(lowA.sample(linearSampler, uvIn).r));
    half yB1 = saturate(nv12Luma(lowB.sample(linearSampler, uvIn).r));
    half yFloor = min(min(yA0, yB0), min(yA1, yB1));
    if (midYNorm < yFloor) {
        half yDropW = smoothstep(half(0.008), half(0.045), yFloor - midYNorm) * corruptW;
        midYNorm = mix(midYNorm, mix(yA0, yB0, tHalf), yDropW);
    }
}
kernel void merge(texture2d<half, access::sample> a [[texture(0)]],
                  texture2d<half, access::sample> b [[texture(1)]],
                  texture2d<half, access::sample> aChroma [[texture(2), function_constant(nv12)]],
                  texture2d<half, access::sample> bChroma [[texture(3), function_constant(nv12)]],
                  texture2d<half, access::sample> lowA [[texture(4)]],
                  texture2d<half, access::sample> lowAChroma [[texture(5)]],
                  texture2d<half, access::sample> lowB [[texture(6)]],
                  texture2d<half, access::sample> lowBChroma [[texture(7)]],
                  texture2d<half, access::sample> lowMid [[texture(8)]],
                  texture2d<half, access::sample> lowMidChroma [[texture(9)]],
                  texture2d<half, access::write> output [[texture(10)]],
                  texture2d<half, access::sample> motionDetail [[texture(11), function_constant(hasMotion)]],
                  constant float4 &offsets [[buffer(0)]],
                  constant float4 &weights [[buffer(1)]],
                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    float2 uv = (float2(gid) + 0.5f) / float2(output.get_width(), output.get_height());
    uint qualityFlags = uint(weights.w + 0.5f);
    uint hdrMode = qualityFlags & 3u;
    bool singleSideDetailDamp = (qualityFlags & 262144u) != 0u;
    bool unverifiedCASDamp = (qualityFlags & 524288u) != 0u;
    bool identityLowFix = (qualityFlags & 1048576u) != 0u;
    bool exactPhaseActive = identityLowFix && ((qualityFlags & 131072u) != 0u);
    float phaseDelta = weights.x - 0.5f;
    constexpr bool hudDehalo = true;
    constexpr bool iconEnvelope = true;
    constexpr bool adaptiveCAS = true;
    bool identityLow = (qualityFlags & 64u) != 0u;
    constexpr bool motionOOBGuard = true;
    constexpr bool shaderGatherOpt = true;
    constexpr bool staticContourGuard = true;
    constexpr bool haloSuppress = true;
    constexpr bool bilateralFlowRescue = true;
    constexpr bool vtBorderGuard = true;
    float2 lowChromaOffset = identityLow ? 0.5f * (offsets.xy + offsets.zw) : float2(0.0f);
    half4 md = half4(0.0);
    bool lowStatic = false;
    bool bilateralRescue = false;
    bool hudDisocc = false;
    if (hasMotion) {
        md = motionDetail.sample(nearestSampler, uv);
        if (md.z >= half(3.5)) md.z -= half(4.0);
        lowStatic = md.z >= half(1.5);
        if (lowStatic) md.z -= half(2.0);
        bilateralRescue = md.w >= half(3.5);
        if (bilateralRescue) md.w -= half(4.0);
        hudDisocc = !bilateralRescue && md.w >= half(1.5);
        if (hudDisocc) md.w -= half(2.0);
    } else if (weights.y > 0.5f) {
        half3 la = lowBlur(lowA, lowAChroma, uv, hdrMode), lb = lowBlur(lowB, lowBChroma, uv, hdrMode);
        lowStatic = length(la - lb) < half(0.012);
    }
    half staticW = half(0.0);
    half3 staticColor = half3(0.0);
    if (lowStatic) {
        half3 ca = sourceColor(a, aChroma, uv, offsets.xy, hdrMode);
        half3 cb = sourceColor(b, bChroma, uv, offsets.zw, hdrMode);
        if (length(ca - cb) < half(0.014)) {
            half release = (iconEnvelope && !(staticContourGuard && hasMotion))
                ? iconEnvelopeRelease(lowA, lowAChroma, lowB, lowBChroma, lowMid, lowMidChroma, uv)
                : half(0.0);
            staticW = half(1.0) - release;
            if (staticContourGuard && nv12 && staticW > half(0.001)) {
                float2 step2 = 2.0f / float2(a.get_width(), a.get_height());
                staticW *= nativeStaticNeighborGateNV12(a, b, uv, step2);
            }
            staticColor = mix(ca, cb, half(weights.x));
            if (staticW >= half(0.999) && !bilateralRescue) {
                output.write(half4(staticColor, half(1.0)), gid);
                return;
            }
        }
    }
    half midRawY = half(catmullRom(lowMid, uv, shaderGatherOpt));
    half2 midUV = lowMidChroma.sample(linearSampler, uv + lowChromaOffset).rg;
    half vtBorderCorruptW = vtBorderGuard
        ? vtVerticalBorderGuardChroma(lowAChroma, lowBChroma, lowMid.get_height(), uv, lowChromaOffset, half(weights.x), midUV)
        : half(0.0);
    if (vtBorderCorruptW > half(0.001)) {
        half midYNorm = saturate(nv12Luma(midRawY));
        vtVerticalBorderGuardLuma(lowA, lowB, lowMid.get_height(), uv, half(weights.x), vtBorderCorruptW, midYNorm);
        midRawY = clamp(fma(midYNorm, half(219.0 / 255.0), half(16.0 / 255.0)), half(16.0 / 255.0), half(235.0 / 255.0));
    }
    half3 midpoint = nv12Color(midRawY, midUV, hdrMode);
    half3 color = midpoint;
    half motionConf = half(0.0);
    if (hasMotion) {
        half wA = md.z;
        half wB = md.w;
        float t = weights.x;
        float2 bestDUV = float2(md.xy);
        float2 uvA = uv + t * bestDUV;
        float2 uvB = uv - (1.0f - t) * bestDUV;
        if (motionOOBGuard) {
            if (!uvInBounds(uvA)) wA = half(0.0);
            if (!uvInBounds(uvB)) wB = half(0.0);
        }
        if (wA + wB > half(0.02)) {
            half conf = max(wA, wB);
            motionConf = conf;
            bool singleSidedHUD = staticContourGuard && hudDehalo
                && ((wB > half(0.70) && wA < half(0.05)) || (wA > half(0.70) && wB < half(0.05)));
            if (!(shaderGatherOpt && identityLow && nv12) || singleSidedHUD
                || (exactPhaseActive && !hudDisocc)) {
                half3 srcA = midpoint, srcB = midpoint;
                half3 baseA = midpoint, baseB = midpoint;
                half3 hiA = half3(0.0), hiB = half3(0.0);
                if (wA > half(0.01)) {
                    srcA = sourceColor(a, aChroma, uvA, offsets.xy, hdrMode);
                    if (!identityLow || !nv12) {
                        baseA = nv12Color(
                            lowA.sample(linearSampler, uvA).r,
                            lowAChroma.sample(linearSampler, uvA + (identityLow ? offsets.xy : float2(0.0f))).rg,
                            hdrMode);
                        hiA = srcA - baseA;
                    } else {
                        baseA = srcA;
                    }
                }
                if (wB > half(0.01)) {
                    srcB = sourceColor(b, bChroma, uvB, offsets.zw, hdrMode);
                    if (!identityLow || !nv12) {
                        baseB = nv12Color(
                            lowB.sample(linearSampler, uvB).r,
                            lowBChroma.sample(linearSampler, uvB + (identityLow ? offsets.zw : float2(0.0f))).rg,
                            hdrMode);
                        hiB = srcB - baseB;
                    } else {
                        baseB = srcB;
                    }
                }
                half3 baseColor = midpoint;
                if (exactPhaseActive && !hudDisocc) {
                    float2 uvMid = uv + phaseDelta * bestDUV;
                    if (!motionOOBGuard || uvInBounds(uvMid)) {
                        half wShift = smoothstep(half(0.08), half(0.45), max(wA, wB));
                        half3 phaseMid = nv12Color(
                            lowMid.sample(linearSampler, uvMid).r,
                            lowMidChroma.sample(linearSampler, uvMid + lowChromaOffset).rg,
                            hdrMode);
                        baseColor = mix(midpoint, phaseMid, wShift);
                    }
                }
                bool rejectUncontaminatedDisocc = false;
                bool verifiedHUDDisocc = false;
                if (singleSidedHUD) {
                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                    half2 curAUV = lowAChroma.sample(
                        linearSampler, uv + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                    half2 curBUV = lowBChroma.sample(
                        linearSampler, uv + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                    half midYNorm = saturate(nv12Luma(midRawY));
                    half3 midC3 = half3(midYNorm, midUV * half(255.0 / 224.0));
                    half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
                    half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
                    half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
                    if (wB > half(0.70) && wA < half(0.05) && (!motionOOBGuard || uvInBounds(uvA))) {
                        half occA = abs(lowA.sample(linearSampler, uvA).r - lowB.sample(linearSampler, uvA).r)
                            * half(255.0 / 219.0);
                        if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                            half baseBY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                            half2 baseBUV = lowBChroma.sample(
                                linearSampler, uvB + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                            half hudY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                            half2 hudUV = lowAChroma.sample(
                                linearSampler, uvA + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                            half3 baseC3 = half3(baseBY, baseBUV * half(255.0 / 224.0));
                            half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                            half3 vMid = midC3 - baseC3;
                            half3 vHud = hudC3 - baseC3;
                            half hLen = length(vHud);
                            half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                            half escCheck = hudDisocc
                                ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                                : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                            if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                baseColor = mix(midpoint, baseB, wB);
                                verifiedHUDDisocc = true;
                            } else if (hudDisocc
                                && max(abs(midYNorm - baseBY), max(abs(midUV.x - baseBUV.x), abs(midUV.y - baseBUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                rejectUncontaminatedDisocc = true;
                            }
                        }
                    } else if (wA > half(0.70) && wB < half(0.05) && (!motionOOBGuard || uvInBounds(uvB))) {
                        half occB = abs(lowA.sample(linearSampler, uvB).r - lowB.sample(linearSampler, uvB).r)
                            * half(255.0 / 219.0);
                        if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                            half baseAY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                            half2 baseAUV = lowAChroma.sample(
                                linearSampler, uvA + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                            half hudY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                            half2 hudUV = lowBChroma.sample(
                                linearSampler, uvB + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                            half3 baseC3 = half3(baseAY, baseAUV * half(255.0 / 224.0));
                            half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                            half3 vMid = midC3 - baseC3;
                            half3 vHud = hudC3 - baseC3;
                            half hLen = length(vHud);
                            half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                            half escCheck = hudDisocc
                                ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                                : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                            if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                baseColor = mix(midpoint, baseA, wA);
                                verifiedHUDDisocc = true;
                            } else if (hudDisocc
                                && max(abs(midYNorm - baseAY), max(abs(midUV.x - baseAUV.x), abs(midUV.y - baseAUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                rejectUncontaminatedDisocc = true;
                            }
                        }
                    }
                }
                if (!rejectUncontaminatedDisocc) {
                    half wa = half(1.0 - t) * wA;
                    half wb = half(t) * wB;
                    half singleSideBilateral = (haloSuppress && !verifiedHUDDisocc)
                        ? smoothstep(half(0.05), half(0.25), min(wA, wB))
                        : half(1.0);
                    half3 detail = (hiA * wa + hiB * wb) / max(wa + wb, half(1e-4));
                    half detailGain = half(1.0);
                    if (singleSideDetailDamp) {
                        if (haloSuppress && !verifiedHUDDisocc && min(wA, wB) < half(0.12)) {
                            half biRamp = smoothstep(half(0.02), half(0.12), min(wA, wB));
                            half3 singleBase = wb > wa ? baseB : baseA;
                            half tightSingleAgree = reverseSmoothstep(half(0.028), half(0.008), length(midpoint - singleBase)) * half(0.65);
                            detailGain = mix(tightSingleAgree, half(1.0), biRamp);
                        }
                    } else if (singleSideBilateral < half(0.999)) {
                        half3 singleBase = wb > wa ? baseB : baseA;
                        half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), length(midpoint - singleBase));
                        detailGain = mix(singleAgree, half(1.0), singleSideBilateral);
                    }
                    half3 envMin = min(midpoint, min(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
                    half3 envMax = max(midpoint, max(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
                    color = clamp(baseColor + conf * detailGain * detail, envMin, envMax);
                    if (exactPhaseActive && !hudDisocc
                        && min(wA, wB) > half(0.15)
                        && (!motionOOBGuard || (uvInBounds(uvA) && uvInBounds(uvB)))) {
                        half3 d4k = abs(srcA - srcB);
                        half err4k = max(d4k.r, max(d4k.g, d4k.b));
                        half exactBiW = smoothstep(half(0.20), half(0.75), min(wA, wB))
                            * reverseSmoothstep(half(0.055), half(0.016), err4k);
                        color = mix(color, mix(srcA, srcB, half(t)), exactBiW);
                        motionConf = max(motionConf, exactBiW);
                    }
                    if (!(identityLow && identityLowFix) && bilateralFlowRescue && bilateralRescue && wA > half(0.02) && wB > half(0.02)) {
                        half3 d4k = abs(srcA - srcB);
                        half err4k = max(d4k.r, max(d4k.g, d4k.b));
                        half agree4k = reverseSmoothstep(half(0.085), half(0.030), err4k);
                        half biW = min(wA, wB) * agree4k;
                        half3 biColor = mix(srcA, srcB, half(t));
                        color = mix(color, biColor, biW);
                        motionConf = max(motionConf, biW);
                        if (staticContourGuard && staticW > half(0.001) && biW > half(0.35)) {
                            half movSup = smoothstep(half(0.35), half(0.75), biW)
                                * smoothstep(half(0.020), half(0.060), length(biColor - staticColor));
                            staticW *= half(1.0) - movSup;
                        }
                    }
                }
            }
        }
    }
    if (weights.z > 0.001f) {
        float2 s = 0.75f / float2(lowMid.get_width(), lowMid.get_height());
        half3 lumaW = hdrMode >= 1u ? half3(0.2627, 0.6780, 0.0593) : half3(0.2126, 0.7152, 0.0722);
        half y = dot(color, lumaW);
        half n = casLuma(lowMid.sample(linearSampler, uv + float2(0.0f, -s.y)).r, hdrMode);
        half so = casLuma(lowMid.sample(linearSampler, uv + float2(0.0f, s.y)).r, hdrMode);
        half e = casLuma(lowMid.sample(linearSampler, uv + float2(s.x, 0.0f)).r, hdrMode);
        half w = casLuma(lowMid.sample(linearSampler, uv + float2(-s.x, 0.0f)).r, hdrMode);
        half mn = min(y, min(min(n, so), min(e, w)));
        half mx = max(y, max(max(n, so), max(e, w)));
        half amp = clamp(min(mn, half(1.0) - mx) / max(mx, half(1e-4)), half(0.0), half(1.0));
        half casGain = adaptiveCAS ? half(1.45) * (half(1.0) - half(0.65) * motionConf) : half(1.0);
        casGain *= (half(1.0) - vtBorderCorruptW);
        if (haloSuppress && hasMotion && !lowStatic && motionConf < half(0.35)) {
            half lowAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
            half lowBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
            half midNormY = saturate(nv12Luma(midRawY));
            half frameDiff = abs(lowAY - lowBY);
            half midEscape = max(half(0.0), max(min(lowAY, lowBY) - midNormY, midNormY - max(lowAY, lowBY)));
            half lowConf = half(1.0) - smoothstep(half(0.05), half(0.35), motionConf);
            half haloW = lowConf
                * smoothstep(half(0.045), half(0.14), frameDiff)
                * smoothstep(half(0.025), half(0.075), midEscape);
            if (unverifiedCASDamp) {
                bool failedMovingMV = abs(md.x) >= half(1e-4) || abs(md.y) >= half(1e-4);
                half unverifiedDamp = lowConf * (failedMovingMV ? half(1.0) : smoothstep(half(0.040), half(0.095), frameDiff));
                casGain *= (half(1.0) - max(half(0.88) * haloW, half(0.55) * unverifiedDamp));
            } else {
                casGain *= (half(1.0) - half(0.88) * haloW);
            }
        }
        half k = max(-half(weights.z) * casGain * sqrt(amp), half(-0.20));
        half sharpY = clamp((y + k * (n + so + e + w)) / (half(1.0) + half(4.0) * k), mn, mx);
        color = saturate(color + half3(sharpY - y));
    }
    if (staticW > half(0.001)) {
        color = mix(color, staticColor, staticW);
    }
    output.write(half4(color, half(1.0)), gid);
}
static inline half lumaToNV12Y(half y) {
    return clamp(fma(y, half(219.0 / 255.0), half(16.0 / 255.0)), half(16.0 / 255.0), half(235.0 / 255.0));
}
// Emits native Rec.709 420v (12.4 MB vs 33.2 MB BGRA at 4K), running 1 thread per 2x2 luma block.
// At exact 2:1 (4K from 1080p), a 20x20 threadgroup tile computes exact separable Catmull-Rom and
// 4-tap CAS directly from SRAM (replacing 80 lowMid texture fetches/block), while operating purely
// in YCbCr with smooth static/dynamic feathering to eliminate RGB round-trips and HUD edge shimmer.
kernel void mergeNV12Out(texture2d<half, access::sample> a [[texture(0)]],
                         texture2d<half, access::sample> b [[texture(1)]],
                         texture2d<half, access::sample> aChroma [[texture(2)]],
                         texture2d<half, access::sample> bChroma [[texture(3)]],
                         texture2d<half, access::sample> lowA [[texture(4)]],
                         texture2d<half, access::sample> lowAChroma [[texture(5)]],
                         texture2d<half, access::sample> lowB [[texture(6)]],
                         texture2d<half, access::sample> lowBChroma [[texture(7)]],
                         texture2d<half, access::sample> lowMid [[texture(8)]],
                         texture2d<half, access::sample> lowMidChroma [[texture(9)]],
                         texture2d<half, access::write> outY [[texture(10)]],
                         texture2d<half, access::write> outUV [[texture(11)]],
                         texture2d<half, access::sample> motionDetail [[texture(12), function_constant(hasMotion)]],
                         constant float4 &offsets [[buffer(0)]],
                         constant float4 &weights [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]],
                         uint2 tgSize [[threads_per_threadgroup]]) {
    threadgroup half midTile[20][20];
    if (exactTwoX) {
        int2 groupBase = int2(gid) - int2(tid);
        int lowW = int(lowMid.get_width());
        int lowH = int(lowMid.get_height());
        uint tgCount = tgSize.x * tgSize.y;
        uint linearTid = tid.y * tgSize.x + tid.x;
        for (uint idx = linearTid; idx < 400; idx += tgCount) {
            uint ty = idx / 20;
            uint tx = idx - ty * 20;
            int sx = clamp(groupBase.x + int(tx) - 2, 0, lowW - 1);
            int sy = clamp(groupBase.y + int(ty) - 2, 0, lowH - 1);
            midTile[ty][tx] = nv12Luma(lowMid.read(uint2(sx, sy)).r);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint halfW = outUV.get_width(), halfH = outUV.get_height();
    if (gid.x >= halfW || gid.y >= halfH) return;
    uint2 base = gid * 2;
    float2 invFull = 1.0f / float2(outY.get_width(), outY.get_height());
    float2 uvCenter = (float2(base) + 1.0f) * invFull;
    uint qualityFlags = uint(weights.w + 0.5f);
    uint hdrMode = qualityFlags & 3u;
    bool singleSideDetailDamp = (qualityFlags & 262144u) != 0u;
    bool unverifiedCASDamp = (qualityFlags & 524288u) != 0u;
    bool identityLowFix = (qualityFlags & 1048576u) != 0u;
    bool bt2020 = hdrMode >= 1u;
    constexpr bool hudDehalo = true;
    constexpr bool iconEnvelope = true;
    constexpr bool adaptiveCAS = true;
    bool identityLow = (qualityFlags & 64u) != 0u;
    constexpr bool motionOOBGuard = true;
    constexpr bool shaderGatherOpt = true;
    constexpr bool staticContourGuard = true;
    constexpr bool haloSuppress = true;
    constexpr bool bilateralFlowRescue = true;
    constexpr bool vtBorderGuard = true;
    bool exactPhaseActive = (qualityFlags & 131072u) != 0u;
    constexpr bool chromaStaticAnchor = true;
    half4 md = half4(0.0);
    bool lowStatic = false;
    bool bilateralRescue = false;
    bool hudDisocc = false;
    if (hasMotion) {
        md = motionDetail.sample(nearestSampler, uvCenter);
        if (md.z >= half(3.5)) md.z -= half(4.0);
        lowStatic = md.z >= half(1.5);
        if (lowStatic) md.z -= half(2.0);
        bilateralRescue = md.w >= half(3.5);
        if (bilateralRescue) md.w -= half(4.0);
        hudDisocc = !bilateralRescue && md.w >= half(1.5);
        if (hudDisocc) md.w -= half(2.0);
    } else if (weights.y > 0.5f) {
        half3 la = lowBlur(lowA, lowAChroma, uvCenter, hdrMode);
        half3 lb = lowBlur(lowB, lowBChroma, uvCenter, hdrMode);
        lowStatic = length(la - lb) < half(0.012);
    }
    half tHalf = half(weights.x);
    float2 lowChromaOffset = identityLow ? 0.5f * (offsets.xy + offsets.zw) : float2(0.0f);
    half iconRelease = (iconEnvelope && !(staticContourGuard && hasMotion) && lowStatic)
        ? iconEnvelopeRelease(lowA, lowAChroma, lowB, lowBChroma, lowMid, lowMidChroma, uvCenter)
        : half(0.0);
    half pairedConfidence = (qualityFlags & 8u) != 0u && hasMotion
        ? (identityLowFix
            ? smoothstep(half(0.05), half(0.45), min(md.z, md.w))
            : smoothstep(half(0.25), half(0.80), min(md.z, md.w)))
        : half(0.0);
    half2 caUV = half2(0.0), cbUV = half2(0.0);
    half yA[4] = { half(0.0), half(0.0), half(0.0), half(0.0) };
    half yB[4] = { half(0.0), half(0.0), half(0.0), half(0.0) };
    half diff2[4] = { half(1.0), half(1.0), half(1.0), half(1.0) };
    if (lowStatic) {
        caUV = aChroma.sample(linearSampler, uvCenter + offsets.xy).rg;
        cbUV = bChroma.sample(linearSampler, uvCenter + offsets.zw).rg;
        yA[0] = a.sample(nearestSampler, (float2(base) + float2(0.5f, 0.5f)) * invFull).r;
        yB[0] = b.sample(nearestSampler, (float2(base) + float2(0.5f, 0.5f)) * invFull).r;
        yA[1] = a.sample(nearestSampler, (float2(base) + float2(1.5f, 0.5f)) * invFull).r;
        yB[1] = b.sample(nearestSampler, (float2(base) + float2(1.5f, 0.5f)) * invFull).r;
        yA[2] = a.sample(nearestSampler, (float2(base) + float2(0.5f, 1.5f)) * invFull).r;
        yB[2] = b.sample(nearestSampler, (float2(base) + float2(0.5f, 1.5f)) * invFull).r;
        yA[3] = a.sample(nearestSampler, (float2(base) + float2(1.5f, 1.5f)) * invFull).r;
        yB[3] = b.sample(nearestSampler, (float2(base) + float2(1.5f, 1.5f)) * invFull).r;
        half2 dCbCr = (caUV - cbUV) * half(255.0 / 224.0);
        half dR = bt2020 ? (half(1.4746) * dCbCr.y) : (half(1.5748) * dCbCr.y);
        half dG = bt2020
            ? fma(half(-0.57135), dCbCr.y, half(-0.16455) * dCbCr.x)
            : fma(half(-0.468124), dCbCr.y, half(-0.187324) * dCbCr.x);
        half dB = bt2020 ? (half(1.8814) * dCbCr.x) : (half(1.8556) * dCbCr.x);
        for (uint k = 0; k < 4; ++k) {
            half dY = (yA[k] - yB[k]) * half(255.0 / 219.0);
            half r = dY + dR;
            half g = dY + dG;
            half bl = dY + dB;
            diff2[k] = r * r + g * g + bl * bl;
        }
        if (!staticContourGuard && !bilateralRescue && pairedConfidence == half(0.0) && iconRelease < half(0.001)
            && max(max(diff2[0], diff2[1]), max(diff2[2], diff2[3])) < half(0.014 * 0.014)) {
            outY.write(half4(mix(yA[0], yB[0], tHalf)), base);
            outY.write(half4(mix(yA[1], yB[1], tHalf)), base + uint2(1, 0));
            outY.write(half4(mix(yA[2], yB[2], tHalf)), base + uint2(0, 1));
            outY.write(half4(mix(yA[3], yB[3], tHalf)), base + uint2(1, 1));
            outUV.write(half4(mix(caUV, cbUV, tHalf), half(0.0), half(0.0)), gid);
            return;
        }
    }
    half2 midUV = lowMidChroma.sample(linearSampler, uvCenter + lowChromaOffset).rg;
    half vtBorderCorruptW = vtBorderGuard
        ? vtVerticalBorderGuardChroma(lowAChroma, lowBChroma, lowMid.get_height(), uvCenter, lowChromaOffset, tHalf, midUV)
        : half(0.0);
    float t = weights.x;
    float phaseDelta = exactPhaseActive ? (t - clamp(floor(t * 8.0f + 0.5f), 1.0f, 7.0f) * 0.125f) : 0.0f;
    float2 bestDUV = float2(md.xy);
    half wA = md.z;
    half wB = md.w;
    bool applyMotion = hasMotion && (wA + wB > half(0.02));
    bool singleSidedHUD = staticContourGuard && hudDehalo
        && ((wB > half(0.70) && wA < half(0.05)) || (wA > half(0.70) && wB < half(0.05)));
    half2 outChroma = midUV;
    half blockChromaDiff4k = half(0.0);
    if (applyMotion && (!(shaderGatherOpt && identityLow) || singleSidedHUD)) {
        float2 uvAC = uvCenter + t * bestDUV;
        float2 uvBC = uvCenter - (1.0f - t) * bestDUV;
        half wAC = (!motionOOBGuard || uvInBounds(uvAC)) ? wA : half(0.0);
        half wBC = (!motionOOBGuard || uvInBounds(uvBC)) ? wB : half(0.0);
        if (wAC + wBC > half(0.02)) {
            half waC = half(1.0 - t) * wAC;
            half wbC = half(t) * wBC;
            half invWABC = half(1.0) / max(waC + wbC, half(1e-4));
            half confC = max(wAC, wBC);
            half2 srcAUV = midUV, srcBUV = midUV;
            half2 hiAUV = half2(0.0), hiBUV = half2(0.0);
            if (wAC > half(0.01)) {
                srcAUV = aChroma.sample(linearSampler, uvAC + offsets.xy).rg;
                if (!identityLow) {
                    hiAUV = srcAUV - lowAChroma.sample(linearSampler, uvAC).rg;
                }
            }
            if (wBC > half(0.01)) {
                srcBUV = bChroma.sample(linearSampler, uvBC + offsets.zw).rg;
                if (!identityLow) {
                    hiBUV = srcBUV - lowBChroma.sample(linearSampler, uvBC).rg;
                }
            }
            half2 baseUVC = midUV;
            half2 phaseMidUVC = midUV;
            if (exactPhaseActive && !hudDisocc) {
                float2 uvMidC = uvCenter + phaseDelta * bestDUV;
                if (!motionOOBGuard || uvInBounds(uvMidC)) {
                    half wShiftC = smoothstep(half(0.08), half(0.45), max(wAC, wBC));
                    half2 sMidUVC = lowMidChroma.sample(linearSampler, uvMidC + lowChromaOffset).rg;
                    phaseMidUVC = mix(midUV, sMidUVC, wShiftC);
                    baseUVC = phaseMidUVC;
                }
            }
            bool rejectUncontaminatedChroma = false;
            bool verifiedHUDChroma = false;
            if (staticContourGuard && hudDehalo) {
                if (wBC > half(0.70) && wAC < half(0.05) && (!motionOOBGuard || uvInBounds(uvAC))) {
                    half occA = abs(lowA.sample(linearSampler, uvAC).r - lowB.sample(linearSampler, uvAC).r)
                        * half(255.0 / 219.0);
                    if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                        half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uvCenter).r));
                        half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uvCenter).r));
                        half curMidY = saturate(nv12Luma(lowMid.sample(linearSampler, uvCenter).r));
                        half2 curAUV = lowAChroma.sample(
                            linearSampler, uvCenter + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                        half2 curBUV = lowBChroma.sample(
                            linearSampler, uvCenter + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                        half baseBYC = saturate(nv12Luma(lowB.sample(linearSampler, uvBC).r));
                        half2 baseBUV = identityLow ? srcBUV : lowBChroma.sample(linearSampler, uvBC).rg;
                        half hudYC = saturate(nv12Luma(lowA.sample(linearSampler, uvAC).r));
                        half2 hudUVC = lowAChroma.sample(
                            linearSampler, uvAC + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                        half3 midC3 = half3(curMidY, midUV * half(255.0 / 224.0));
                        half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
                        half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
                        half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
                        half3 baseC3 = half3(baseBYC, baseBUV * half(255.0 / 224.0));
                        half3 hudC3 = half3(hudYC, hudUVC * half(255.0 / 224.0));
                        half3 vMid = midC3 - baseC3;
                        half3 vHud = hudC3 - baseC3;
                        half hLen = length(vHud);
                        half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                        half escCheck = hudDisocc
                            ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                            : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                        if (escCheck >= half(0.028) && toward >= half(0.025)) {
                            baseUVC = mix(midUV, baseBUV, wBC);
                            verifiedHUDChroma = true;
                        } else if (hudDisocc
                            && max(abs(curMidY - baseBYC), max(abs(midUV.x - baseBUV.x), abs(midUV.y - baseBUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                            rejectUncontaminatedChroma = true;
                        }
                    }
                } else if (wAC > half(0.70) && wBC < half(0.05) && (!motionOOBGuard || uvInBounds(uvBC))) {
                    half occB = abs(lowA.sample(linearSampler, uvBC).r - lowB.sample(linearSampler, uvBC).r)
                        * half(255.0 / 219.0);
                    if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                        half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uvCenter).r));
                        half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uvCenter).r));
                        half curMidY = saturate(nv12Luma(lowMid.sample(linearSampler, uvCenter).r));
                        half2 curAUV = lowAChroma.sample(
                            linearSampler, uvCenter + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                        half2 curBUV = lowBChroma.sample(
                            linearSampler, uvCenter + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                        half baseAYC = saturate(nv12Luma(lowA.sample(linearSampler, uvAC).r));
                        half2 baseAUV = identityLow ? srcAUV : lowAChroma.sample(linearSampler, uvAC).rg;
                        half hudYC = saturate(nv12Luma(lowB.sample(linearSampler, uvBC).r));
                        half2 hudUVC = lowBChroma.sample(
                            linearSampler, uvBC + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                        half3 midC3 = half3(curMidY, midUV * half(255.0 / 224.0));
                        half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
                        half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
                        half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
                        half3 baseC3 = half3(baseAYC, baseAUV * half(255.0 / 224.0));
                        half3 hudC3 = half3(hudYC, hudUVC * half(255.0 / 224.0));
                        half3 vMid = midC3 - baseC3;
                        half3 vHud = hudC3 - baseC3;
                        half hLen = length(vHud);
                        half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                        half escCheck = hudDisocc
                            ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                            : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                        if (escCheck >= half(0.028) && toward >= half(0.025)) {
                            baseUVC = mix(midUV, baseAUV, wAC);
                            verifiedHUDChroma = true;
                        } else if (hudDisocc
                            && max(abs(curMidY - baseAYC), max(abs(midUV.x - baseAUV.x), abs(midUV.y - baseAUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                            rejectUncontaminatedChroma = true;
                        }
                    }
                }
            }
            if (!rejectUncontaminatedChroma) {
                half chromaBilateral = (haloSuppress && !verifiedHUDChroma)
                    ? smoothstep(half(0.05), half(0.25), min(wAC, wBC))
                    : half(1.0);
                half2 detailUV = (hiAUV * waC + hiBUV * wbC) * invWABC;
                half2 uvMin = min(phaseMidUVC, min(wAC > half(0.1) ? srcAUV : phaseMidUVC, wBC > half(0.1) ? srcBUV : phaseMidUVC));
                half2 uvMax = max(phaseMidUVC, max(wAC > half(0.1) ? srcAUV : phaseMidUVC, wBC > half(0.1) ? srcBUV : phaseMidUVC));
                outChroma = clamp(baseUVC + confC * chromaBilateral * detailUV, uvMin, uvMax);
                if (exactPhaseActive && !hudDisocc && min(wAC, wBC) > half(0.15)) {
                    half2 dC4k = abs(srcAUV - srcBUV) * half(255.0 / 224.0);
                    blockChromaDiff4k = max(dC4k.x, dC4k.y);
                    half dY4kC = abs(a.sample(linearSampler, uvAC).r - b.sample(linearSampler, uvBC).r)
                        * half(255.0 / 219.0);
                    half err4kC = max(dY4kC, blockChromaDiff4k);
                    half exactBiWC = smoothstep(half(0.20), half(0.75), min(wAC, wBC))
                        * reverseSmoothstep(half(0.055), half(0.016), err4kC);
                    outChroma = mix(outChroma, mix(srcAUV, srcBUV, tHalf), exactBiWC);
                }
                if (!(identityLow && identityLowFix) && bilateralFlowRescue && bilateralRescue && wAC > half(0.02) && wBC > half(0.02)) {
                    half2 dC4k = abs(srcAUV - srcBUV) * half(255.0 / 224.0);
                    blockChromaDiff4k = max(dC4k.x, dC4k.y);
                    half dY4kC = abs(a.sample(linearSampler, uvAC).r - b.sample(linearSampler, uvBC).r)
                        * half(255.0 / 219.0);
                    half err4kC = max(dY4kC, blockChromaDiff4k);
                    half agree4kC = reverseSmoothstep(half(0.085), half(0.030), err4kC);
                    half biWC = min(wAC, wBC) * agree4kC;
                    outChroma = mix(outChroma, mix(srcAUV, srcBUV, tHalf), biWC);
                }
            }
        }
    }
    half catY[4];
    half t00 = half(0.0), t01 = half(0.0), t02 = half(0.0);
    half t10 = half(0.0), t11 = half(0.0), t12 = half(0.0);
    half t20 = half(0.0), t21 = half(0.0), t22 = half(0.0);
    if (exactTwoX) {
        uint lx = tid.x + 2;
        uint ly = tid.y + 2;
        const half c0 = half(-3.0 / 128.0);
        const half c1 = half(29.0 / 128.0);
        const half c2 = half(111.0 / 128.0);
        const half c3 = half(-9.0 / 128.0);
        half rowL[5];
        half rowR[5];
        for (uint r = 0; r < 5; ++r) {
            uint ry = ly - 2 + r;
            half s0 = midTile[ry][lx - 2];
            half s1 = midTile[ry][lx - 1];
            half s2 = midTile[ry][lx];
            half s3 = midTile[ry][lx + 1];
            half s4 = midTile[ry][lx + 2];
            rowL[r] = fma(c0, s0, fma(c1, s1, fma(c2, s2, c3 * s3)));
            rowR[r] = fma(c3, s1, fma(c2, s2, fma(c1, s3, c0 * s4)));
        }
        catY[0] = saturate(fma(c0, rowL[0], fma(c1, rowL[1], fma(c2, rowL[2], c3 * rowL[3]))));
        catY[1] = saturate(fma(c0, rowR[0], fma(c1, rowR[1], fma(c2, rowR[2], c3 * rowR[3]))));
        catY[2] = saturate(fma(c3, rowL[1], fma(c2, rowL[2], fma(c1, rowL[3], c0 * rowL[4]))));
        catY[3] = saturate(fma(c3, rowR[1], fma(c2, rowR[2], fma(c1, rowR[3], c0 * rowR[4]))));
        t00 = saturate(midTile[ly - 1][lx - 1]);
        t01 = saturate(midTile[ly - 1][lx]);
        t02 = saturate(midTile[ly - 1][lx + 1]);
        t10 = saturate(midTile[ly][lx - 1]);
        t11 = saturate(midTile[ly][lx]);
        t12 = saturate(midTile[ly][lx + 1]);
        t20 = saturate(midTile[ly + 1][lx - 1]);
        t21 = saturate(midTile[ly + 1][lx]);
        t22 = saturate(midTile[ly + 1][lx + 1]);
        // 2x2 neighborhood anti-ringing clamp from the threadgroup SRAM tile (zero extra fetches).
        catY[0] = clamp(catY[0], min(min(t00, t01), min(t10, t11)), max(max(t00, t01), max(t10, t11)));
        catY[1] = clamp(catY[1], min(min(t01, t02), min(t11, t12)), max(max(t01, t02), max(t11, t12)));
        catY[2] = clamp(catY[2], min(min(t10, t11), min(t20, t21)), max(max(t10, t11), max(t20, t21)));
        catY[3] = clamp(catY[3], min(min(t11, t12), min(t21, t22)), max(max(t11, t12), max(t21, t22)));
    }
    float2 casStep = 0.75f / float2(lowMid.get_width(), lowMid.get_height());
    half staticWeightSum = half(0.0);
    for (uint dy = 0; dy < 2; ++dy) {
        for (uint dx = 0; dx < 2; ++dx) {
            uint k = dy * 2 + dx;
            uint2 px = base + uint2(dx, dy);
            half staticW = lowStatic
                ? reverseSmoothstep(half(0.022), half(0.011), sqrt(diff2[k])) * (half(1.0) - iconRelease)
                : half(0.0);
            float2 uv = (float2(px) + 0.5f) * invFull;
            if (staticContourGuard && staticW > half(0.001)) {
                staticW *= nativeStaticNeighborGateNV12(a, b, uv, 2.0f * invFull);
            }
            if (staticW >= half(0.999) && pairedConfidence == half(0.0) && !bilateralRescue) {
                staticWeightSum += staticW;
                outY.write(half4(mix(yA[k], yB[k], tHalf)), px);
                continue;
            }
            half midY = exactTwoX ? catY[k] : saturate(nv12Luma(half(catmullRom(lowMid, uv, shaderGatherOpt))));
            if (vtBorderCorruptW > half(0.001)) {
                vtVerticalBorderGuardLuma(lowA, lowB, lowMid.get_height(), uv, tHalf, vtBorderCorruptW, midY);
            }
            half y = midY;
            half alignedY = midY;
            half alignedWeight = half(0.0);
            bool appliedPixelMotion = false;
            half pixelMotionConf = half(0.0);
            if (applyMotion) {
                float2 uvA = uv + t * bestDUV;
                float2 uvB = uv - (1.0f - t) * bestDUV;
                half pwA = (!motionOOBGuard || uvInBounds(uvA)) ? wA : half(0.0);
                half pwB = (!motionOOBGuard || uvInBounds(uvB)) ? wB : half(0.0);
                if (pwA + pwB > half(0.02)) {
                    appliedPixelMotion = true;
                    half pwa = half(1.0 - t) * pwA;
                    half pwb = half(t) * pwB;
                    half pInvWAB = half(1.0) / max(pwa + pwb, half(1e-4));
                    half pConf = max(pwA, pwB);
                    pixelMotionConf = pConf;
                    half pixelPairedConf = (qualityFlags & 8u) != 0u
                        ? (identityLowFix
                            ? smoothstep(half(0.05), half(0.45), min(pwA, pwB))
                            : smoothstep(half(0.25), half(0.80), min(pwA, pwB)))
                        : half(0.0);
                    bool identityExact = identityLowFix
                        && (exactPhaseActive && !hudDisocc && min(pwA, pwB) > half(0.15));
                    bool needsA = !(shaderGatherOpt && identityLow)
                        || (hudDehalo && pwA > half(0.70) && pwB < half(0.05))
                        || pixelPairedConf > half(0.0)
                        || identityExact;
                    bool needsB = !(shaderGatherOpt && identityLow)
                        || (hudDehalo && pwB > half(0.70) && pwA < half(0.05))
                        || pixelPairedConf > half(0.0)
                        || identityExact;
                    half srcAY = midY, srcBY = midY;
                    half baseAY = midY, baseBY = midY;
                    half hiAY = half(0.0), hiBY = half(0.0);
                    if (pwA > half(0.01) && needsA) {
                        srcAY = saturate(nv12Luma(a.sample(linearSampler, uvA).r));
                        if (identityLow) {
                            baseAY = srcAY;
                        } else {
                            baseAY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                            hiAY = srcAY - baseAY;
                        }
                    }
                    if (pwB > half(0.01) && needsB) {
                        srcBY = saturate(nv12Luma(b.sample(linearSampler, uvB).r));
                        if (identityLow) {
                            baseBY = srcBY;
                        } else {
                            baseBY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                            hiBY = srcBY - baseBY;
                        }
                    }
                    half baseY = midY;
                    half phaseMidY = midY;
                    if (exactPhaseActive && !hudDisocc) {
                        float2 uvMid = uv + phaseDelta * bestDUV;
                        if (!motionOOBGuard || uvInBounds(uvMid)) {
                            half wShiftY = smoothstep(half(0.08), half(0.45), max(pwA, pwB));
                            half sMidY = saturate(nv12Luma(lowMid.sample(linearSampler, uvMid).r));
                            phaseMidY = mix(midY, sMidY, wShiftY);
                            baseY = phaseMidY;
                        }
                    }
                    bool rejectUncontaminatedY = false;
                    bool verifiedHUDY = false;
                    if (hudDehalo) {
                        if (pwB > half(0.70) && pwA < half(0.05)) {
                            half pull = singleSideDetailDamp
                                ? half(0.0)
                                : (pwB * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseBY))) * half(0.45));
                            if (staticContourGuard && (!motionOOBGuard || uvInBounds(uvA))) {
                                half occA = abs(lowA.sample(linearSampler, uvA).r - lowB.sample(linearSampler, uvA).r)
                                    * half(255.0 / 219.0);
                                if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                                    half2 curAUV = lowAChroma.sample(
                                        linearSampler, uv + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                                    half2 curBUV = lowBChroma.sample(
                                        linearSampler, uv + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                                    half2 baseBUV = lowBChroma.sample(
                                        linearSampler, uvB + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                                    half hudY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                                    half2 hudUV = lowAChroma.sample(
                                        linearSampler, uvA + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                                    half3 midC3 = half3(midY, midUV * half(255.0 / 224.0));
                                    half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
                                    half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
                                    half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
                                    half3 baseC3 = half3(baseBY, baseBUV * half(255.0 / 224.0));
                                    half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                                    half3 vMid = midC3 - baseC3;
                                    half3 vHud = hudC3 - baseC3;
                                    half hLen = length(vHud);
                                    half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                                    half escCheck = hudDisocc
                                        ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                                        : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                                    if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                        pull = max(pull, pwB);
                                        verifiedHUDY = true;
                                    } else if (hudDisocc
                                        && max(abs(midY - baseBY), max(abs(midUV.x - baseBUV.x), abs(midUV.y - baseBUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                        rejectUncontaminatedY = true;
                                        pull = half(0.0);
                                    }
                                }
                            }
                            baseY = mix(midY, baseBY, pull);
                        } else if (pwA > half(0.70) && pwB < half(0.05)) {
                            half pull = singleSideDetailDamp
                                ? half(0.0)
                                : (pwA * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseAY))) * half(0.45));
                            if (staticContourGuard && (!motionOOBGuard || uvInBounds(uvB))) {
                                half occB = abs(lowA.sample(linearSampler, uvB).r - lowB.sample(linearSampler, uvB).r)
                                    * half(255.0 / 219.0);
                                if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                                    half2 curAUV = lowAChroma.sample(
                                        linearSampler, uv + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                                    half2 curBUV = lowBChroma.sample(
                                        linearSampler, uv + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                                    half2 baseAUV = lowAChroma.sample(
                                        linearSampler, uvA + (identityLow && identityLowFix ? offsets.xy : float2(0.0f))).rg;
                                    half hudY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                                    half2 hudUV = lowBChroma.sample(
                                        linearSampler, uvB + (identityLow && identityLowFix ? offsets.zw : float2(0.0f))).rg;
                                    half3 midC3 = half3(midY, midUV * half(255.0 / 224.0));
                                    half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
                                    half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
                                    half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
                                    half3 baseC3 = half3(baseAY, baseAUV * half(255.0 / 224.0));
                                    half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                                    half3 vMid = midC3 - baseC3;
                                    half3 vHud = hudC3 - baseC3;
                                    half hLen = length(vHud);
                                    half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                                    half escCheck = hudDisocc
                                        ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                                        : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                                    if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                        pull = max(pull, pwA);
                                        verifiedHUDY = true;
                                    } else if (hudDisocc
                                        && max(abs(midY - baseAY), max(abs(midUV.x - baseAUV.x), abs(midUV.y - baseAUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                        rejectUncontaminatedY = true;
                                        pull = half(0.0);
                                    }
                                }
                            }
                            baseY = mix(midY, baseAY, pull);
                        }
                    }
                    if ((needsA || needsB) && !rejectUncontaminatedY) {
                        half detailY = (hiAY * pwa + hiBY * pwb) * pInvWAB;
                        half lumaDetailGain = half(1.0);
                        if (singleSideDetailDamp) {
                            if (haloSuppress && !verifiedHUDY && min(pwA, pwB) < half(0.12)) {
                                half biRamp = smoothstep(half(0.02), half(0.12), min(pwA, pwB));
                                half singleBaseY = pwb > pwa ? baseBY : baseAY;
                                half tightSingleAgree = reverseSmoothstep(half(0.028), half(0.008), abs(midY - singleBaseY)) * half(0.65);
                                lumaDetailGain = mix(tightSingleAgree, half(1.0), biRamp);
                            }
                        } else if (haloSuppress && !verifiedHUDY && min(pwA, pwB) < half(0.25)) {
                            half bilateralW = smoothstep(half(0.05), half(0.25), min(pwA, pwB));
                            half singleBaseY = pwb > pwa ? baseBY : baseAY;
                            half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), abs(midY - singleBaseY));
                            lumaDetailGain = mix(singleAgree, half(1.0), bilateralW);
                        }
                        half envMinY = min(phaseMidY, min(pwA > half(0.1) ? srcAY : phaseMidY, pwB > half(0.1) ? srcBY : phaseMidY));
                        half envMaxY = max(phaseMidY, max(pwA > half(0.1) ? srcAY : phaseMidY, pwB > half(0.1) ? srcBY : phaseMidY));
                        y = clamp(baseY + pConf * lumaDetailGain * detailY, envMinY, envMaxY);
                        if (exactPhaseActive && !hudDisocc && min(pwA, pwB) > half(0.15)) {
                            half err4kY = max(abs(srcAY - srcBY), blockChromaDiff4k);
                            half exactBiWY = smoothstep(half(0.20), half(0.75), min(pwA, pwB))
                                * reverseSmoothstep(half(0.055), half(0.016), err4kY);
                            y = mix(y, mix(srcAY, srcBY, tHalf), exactBiWY);
                            pixelMotionConf = max(pixelMotionConf, exactBiWY);
                        }
                        if (!(identityLow && identityLowFix) && bilateralFlowRescue && bilateralRescue && pwA > half(0.02) && pwB > half(0.02)) {
                            half err4kY = max(abs(srcAY - srcBY), blockChromaDiff4k);
                            half agree4kY = reverseSmoothstep(half(0.085), half(0.030), err4kY);
                            half biWY = min(pwA, pwB) * agree4kY;
                            y = mix(y, mix(srcAY, srcBY, tHalf), biWY);
                            pixelMotionConf = max(pixelMotionConf, biWY);
                        }
                    }
                    if (pixelPairedConf > half(0.0)) {
                        half agrees = half(1.0) - smoothstep(half(0.012), half(0.04), abs(srcAY - srcBY));
                        alignedWeight = pixelPairedConf * agrees;
                        alignedY = mix(srcAY, srcBY, tHalf);
                        if (staticW > half(0.0)) {
                            // A thin moving stroke can lie between its two original positions.
                            // Require its direction of contrast change to agree with the VT midpoint.
                            half originalY = nv12Luma(mix(yA[k], yB[k], tHalf));
                            half movement = clamp(sign(alignedY - originalY) * (midY - originalY),
                                                  half(0.0), half(1.0));
                            staticW *= half(1.0)
                                - alignedWeight * smoothstep(half(0.025), half(0.10), movement);
                        }
                    }
                    if (staticContourGuard && staticW > half(0.001) && min(pwA, pwB) > half(0.35)) {
                        half origY = saturate(nv12Luma(mix(yA[k], yB[k], tHalf)));
                        half movY = mix(srcAY, srcBY, tHalf);
                        half movSup = smoothstep(half(0.35), half(0.75), min(pwA, pwB))
                            * smoothstep(half(0.020), half(0.060), abs(movY - origY));
                        staticW *= half(1.0) - movSup;
                    }
                }
            }
            bool allowStrokeRecover = !appliedPixelMotion
                || (staticContourGuard && (min(wA, wB) < half(0.35) || bilateralRescue));
            if (hudDehalo && !lowStatic && allowStrokeRecover && weights.y > 0.5f) {
                half syA = a.sample(nearestSampler, uv).r;
                half syB = b.sample(nearestSampler, uv).r;
                half dSY = abs(syA - syB) * half(255.0 / 219.0);
                if (dSY < half(0.012)) {
                    half nbrGate = staticContourGuard
                        ? nativeStaticNeighborGateNV12(a, b, uv, 2.0f * invFull)
                        : half(1.0);
                    half localStaticSpan = (staticContourGuard && nbrGate > half(0.1))
                        ? nativeStaticLocalContrastNV12(
                            a, aChroma, b, bChroma, uv, invFull, offsets, half(0.5) * (syA + syB),
                            chromaStaticAnchor, haloSuppress ? 4 : 2)
                        : half(0.0);
                    bool strongLocalEdge = staticContourGuard && localStaticSpan >= half(0.10);
                    bool contrastOK = !staticContourGuard
                        || (nbrGate > half(0.1)
                            && (strongLocalEdge
                                || (!appliedPixelMotion
                                    && hasStaticContrastAnchor(
                                        lowA, lowAChroma, lowB, lowBChroma, uv,
                                        1.0f / float2(lowA.get_width(), lowA.get_height()), chromaStaticAnchor))));
                    if (contrastOK) {
                        half lowAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                        half lowBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                        half midDev = max(half(0.0), max(min(lowAY, lowBY) - midY, midY - max(lowAY, lowBY)));
                        half midGate = strongLocalEdge
                            ? half(1.0)
                            : (half(1.0) - smoothstep(half(0.025), half(0.065), midDev));
                        half2 scA = aChroma.sample(linearSampler, uvCenter + offsets.xy).rg;
                        half2 scB = bChroma.sample(linearSampler, uvCenter + offsets.zw).rg;
                        half dSC = length((scA - scB) * half(255.0 / 224.0));
                        half strokeW = (half(1.0) - smoothstep(half(0.005), half(0.012), dSY))
                            * (half(1.0) - smoothstep(half(0.012), half(0.024), dSC))
                            * midGate
                            * nbrGate;
                        if (strokeW > half(0.01)) {
                            yA[k] = syA;
                            yB[k] = syB;
                            caUV = scA;
                            cbUV = scB;
                            staticW = max(staticW, strokeW);
                        }
                    }
                }
            }
            if (weights.z > 0.001f) {
                half n, so, e, w;
                if (exactTwoX) {
                    if (dx == 0) {
                        half xm0 = fma(half(0.25), t00, half(0.75) * t01);
                        half xm1 = fma(half(0.25), t10, half(0.75) * t11);
                        half xm2 = fma(half(0.25), t20, half(0.75) * t21);
                        if (dy == 0) {
                            n = xm0;
                            so = (xm1 + xm2) * half(0.5);
                            w = fma(half(0.25), t00, half(0.75) * t10);
                            e = fma(half(0.125), t01 + t02, half(0.375) * (t11 + t12));
                        } else {
                            n = (xm0 + xm1) * half(0.5);
                            so = xm2;
                            w = fma(half(0.75), t10, half(0.25) * t20);
                            e = fma(half(0.375), t11 + t12, half(0.125) * (t21 + t22));
                        }
                    } else {
                        half xp0 = fma(half(0.75), t01, half(0.25) * t02);
                        half xp1 = fma(half(0.75), t11, half(0.25) * t12);
                        half xp2 = fma(half(0.75), t21, half(0.25) * t22);
                        if (dy == 0) {
                            n = xp0;
                            so = (xp1 + xp2) * half(0.5);
                            w = fma(half(0.125), t00 + t01, half(0.375) * (t10 + t11));
                            e = fma(half(0.25), t02, half(0.75) * t12);
                        } else {
                            n = (xp0 + xp1) * half(0.5);
                            so = xp2;
                            w = fma(half(0.375), t10 + t11, half(0.125) * (t20 + t21));
                            e = fma(half(0.75), t12, half(0.25) * t22);
                        }
                    }
                } else {
                    n = saturate(nv12Luma(lowMid.sample(linearSampler, uv + float2(0.0f, -casStep.y)).r));
                    so = saturate(nv12Luma(lowMid.sample(linearSampler, uv + float2(0.0f, casStep.y)).r));
                    e = saturate(nv12Luma(lowMid.sample(linearSampler, uv + float2(casStep.x, 0.0f)).r));
                    w = saturate(nv12Luma(lowMid.sample(linearSampler, uv + float2(-casStep.x, 0.0f)).r));
                }
                half mn = min(y, min(min(n, so), min(e, w)));
                half mx = max(y, max(max(n, so), max(e, w)));
                half amp = clamp(min(mn, half(1.0) - mx) / max(mx, half(1e-4)), half(0.0), half(1.0));
                half motionConf = appliedPixelMotion ? pixelMotionConf : half(0.0);
                half casGain = adaptiveCAS ? half(1.45) * (half(1.0) - half(0.65) * motionConf) : half(1.0);
                casGain *= (half(1.0) - vtBorderCorruptW);
                if (haloSuppress && hasMotion && !lowStatic && motionConf < half(0.35)) {
                    half lowAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                    half lowBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                    half frameDiff = abs(lowAY - lowBY);
                    half midEscape = max(half(0.0), max(min(lowAY, lowBY) - midY, midY - max(lowAY, lowBY)));
                    half lowConf = half(1.0) - smoothstep(half(0.05), half(0.35), motionConf);
                    half haloW = lowConf
                        * smoothstep(half(0.045), half(0.14), frameDiff)
                        * smoothstep(half(0.025), half(0.075), midEscape);
                    if (unverifiedCASDamp) {
                        bool failedMovingMV = abs(md.x) >= half(1e-4) || abs(md.y) >= half(1e-4);
                        half unverifiedDamp = lowConf * (failedMovingMV ? half(1.0) : smoothstep(half(0.040), half(0.095), frameDiff));
                        casGain *= (half(1.0) - max(half(0.88) * haloW, half(0.55) * unverifiedDamp));
                    } else {
                        casGain *= (half(1.0) - half(0.88) * haloW);
                    }
                }
                half kCas = max(-half(weights.z) * casGain * sqrt(amp), half(-0.20));
                y = clamp((y + kCas * (n + so + e + w)) / (half(1.0) + half(4.0) * kCas), mn, mx);
            }
            half yRaw = lumaToNV12Y(mix(y, alignedY, alignedWeight));
            staticWeightSum += staticW;
            if (staticW > half(0.001)) {
                yRaw = mix(yRaw, mix(yA[k], yB[k], tHalf), staticW);
            }
            outY.write(half4(yRaw), px);
        }
    }
    if (staticWeightSum > half(0.001)) {
        outChroma = mix(outChroma, mix(caUV, cbUV, tHalf), min(half(1.0), staticWeightSum * half(0.25)));
    }
    outUV.write(half4(outChroma, half(0.0), half(0.0)), gid);
}

// ============================================================================
// Universal Pre-VT Static HUD Separation, Dekel Gradient Persistence & Pull-Push
// (Porter & Duff SIGGRAPH 1984 / Canny TPAMI 1986 / Burt & Adelson 1983 /
//  Kraus & Strengert Eurographics 2007 / Dekel et al. CVPR 2017 / AMD FSR 3 UI separation)
// Removes multi-frame persistent opaque and semi-transparent HUD overlays from 1056p and
// 720p panning VT inputs so Apple VT interpolates unobstructed world motion without HUD
// ghosts or dark outline haze, then the 4K pass restores crisp opaque HUD via static lock
// and semi-transparent HUD rings/borders via native 4K-sharp Porter-Duff reconstruction.
// ============================================================================

kernel void updateHUDPersistMap(
    texture2d<half, access::read> lowA [[texture(0)]],
    texture2d<half, access::sample> lowAChroma [[texture(1)]],
    texture2d<half, access::read> lowB [[texture(2)]],
    texture2d<half, access::sample> lowBChroma [[texture(3)]],
    texture2d<half, access::read> anchorMap [[texture(4)]],
    texture2d<half, access::read> prevPersist [[texture(5)]],
    texture2d<half, access::write> nextPersist [[texture(6)]],
    constant uint &sceneMoving [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = nextPersist.get_width(), h = nextPersist.get_height();
    if (gid.x >= w || gid.y >= h) return;
    half4 prev = ((sceneMoving & 2u) != 0u) ? half4(0.0) : prevPersist.read(gid);
    uint prevOpq = uint(fma(float(prev.r), 255.0f, 0.5f));
    uint prevEdg = uint(fma(float(prev.g), 255.0f, 0.5f));
    if (hybridComputeFastPath && (sceneMoving & 1u) == 0u && prevOpq == 0u && prevEdg == 0u) {
        nextPersist.write(half4(half(0.0)), gid);
        return;
    }

    half yA = saturate(nv12Luma(lowA.read(gid).r));
    half yB = saturate(nv12Luma(lowB.read(gid).r));
    uint aBits = uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f));
    uint outOpq = 0u;
    half outRefY = half(0.0);
    // Reference-anchored opaque persistence: lock initial luma refY (.b) at age 1 and reject
    // cumulative drift >= 0.012 across frames so slowly drifting 3D foreground silhouettes cannot
    // random-walk to minAge while bit-exact 2D HUD overlays persist indefinitely.
    bool opqChromaOK = true;
    if (!hybridComputeFastPath) {
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        half2 cA = lowAChroma.sample(linearSampler, uv).rg;
        half2 cB = lowBChroma.sample(linearSampler, uv).rg;
        half2 dC = abs(cA - cB) * half(255.0 / 224.0);
        opqChromaOK = max(dC.x, dC.y) < half(0.016);
    }
    // When hybridComputeFastPath is enabled, buildStaticAnchorMap already guarantees
    // max(dC.x, dC.y) < 0.014 < 0.016 whenever bit 2u is set.
    if (abs(yA - yB) < half(0.012) && opqChromaOK && (aBits & 2u) != 0u) {
        if (prevOpq == 0u) {
            outOpq = ((sceneMoving & 1u) != 0u) ? 1u : 0u;
            outRefY = (outOpq > 0u) ? yB : half(0.0);
        } else if (abs(yB - prev.b) < half(0.012)) {
            outOpq = ((sceneMoving & 1u) != 0u) ? min(255u, prevOpq + 1u) : prevOpq;
            outRefY = prev.b;
        }
    }

    // Dekel et al. (CVPR 2017 §3.1) persistent static spatial gradient for semi-transparent overlays,
    // anchored to initial gradient angle (.a) so rotating 3D foreground contours cannot random-walk.
    uint xm = (gid.x > 0u) ? gid.x - 1u : 0u;
    uint xp = (gid.x + 1u < w) ? gid.x + 1u : w - 1u;
    uint ym = (gid.y > 0u) ? gid.y - 1u : 0u;
    uint yp = (gid.y + 1u < h) ? gid.y + 1u : h - 1u;
    half2 gA = half2(
        saturate(nv12Luma(lowA.read(uint2(xp, gid.y)).r)) - saturate(nv12Luma(lowA.read(uint2(xm, gid.y)).r)),
        saturate(nv12Luma(lowA.read(uint2(gid.x, yp)).r)) - saturate(nv12Luma(lowA.read(uint2(gid.x, ym)).r))
    ) * half(0.5);
    half2 gB = half2(
        saturate(nv12Luma(lowB.read(uint2(xp, gid.y)).r)) - saturate(nv12Luma(lowB.read(uint2(xm, gid.y)).r)),
        saturate(nv12Luma(lowB.read(uint2(gid.x, yp)).r)) - saturate(nv12Luma(lowB.read(uint2(gid.x, ym)).r))
    ) * half(0.5);
    uint outEdg = 0u;
    half outRefAng = half(0.0);
    // Polarity-invariant axial gradient orientation persistence (Dekel et al. CVPR 2017 §3.1;
    // Bigun & Granlund ICCV 1987; Freeman & Adelson TPAMI 1991): for I = a*H + (1-a)*B, the edge
    // term (H - B) * grad(a) reverses sign (cos = -1) and varies widely in magnitude as moving
    // background B(t) sweeps across border luminance H (e.g. shadow <-> sky behind a dark-gray
    // ring), while its unoriented axial normal (|cos| >= 0.88) stays locked to the static HUD contour.
    if (hybridComputeFastPath) {
        float2 gAf = float2(gA);
        float2 gBf = float2(gB);
        float mA2 = dot(gAf, gAf);
        float mB2 = dot(gBf, gBf);
        if (mA2 >= 8.1e-5f && mB2 >= 8.1e-5f) {
            float mA = sqrt(mA2);
            float mB = sqrt(mB2);
            float cosSim = abs(dot(gAf, gBf)) / (mA * mB + 1e-6f);
            if (cosSim >= 0.88f) {
                if (prevEdg == 0u) {
                    outEdg = ((sceneMoving & 1u) != 0u) ? 1u : 0u;
                    if (outEdg > 0u) {
                        float angB = atan2(gBf.y, gBf.x);
                        outRefAng = half(angB * (1.0f / (2.0f * M_PI_F)) + 0.5f);
                    }
                } else {
                    float refRad = (float(prev.a) - 0.5f) * (2.0f * M_PI_F);
                    float refCos = abs(dot(gBf / mB, float2(cos(refRad), sin(refRad))));
                    if (refCos >= 0.88f) {
                        outEdg = ((sceneMoving & 1u) != 0u) ? min(255u, prevEdg + 1u) : prevEdg;
                        outRefAng = prev.a;
                    }
                }
            }
        }
    } else {
        float mA = length(float2(gA));
        float mB = length(float2(gB));
        float cosSim = abs(dot(float2(gA), float2(gB))) / (mA * mB + 1e-6f);
        if (mA >= 0.009f && mB >= 0.009f && cosSim >= 0.88f) {
            if (prevEdg == 0u) {
                outEdg = ((sceneMoving & 1u) != 0u) ? 1u : 0u;
                if (outEdg > 0u) {
                    float angB = atan2(float(gB.y), float(gB.x));
                    outRefAng = half(angB * (1.0f / (2.0f * M_PI_F)) + 0.5f);
                }
            } else {
                float refRad = (float(prev.a) - 0.5f) * (2.0f * M_PI_F);
                float refCos = abs(dot(float2(gB) / mB, float2(cos(refRad), sin(refRad))));
                if (refCos >= 0.88f) {
                    outEdg = ((sceneMoving & 1u) != 0u) ? min(255u, prevEdg + 1u) : prevEdg;
                    outRefAng = prev.a;
                }
            }
        }
    }
    nextPersist.write(
        half4(half(outOpq) * half(1.0 / 255.0), half(outEdg) * half(1.0 / 255.0), outRefY, outRefAng), gid);
}

// Sparse Pre-VT HUD zone front-end:
// Pass 1: 4x4 opaque-persistence tile detector using 4x .gather(component::x) at 1:1 (1056p) + early exit.
kernel void poolOpqZoneRaw4x(
    texture2d<half, access::sample> persistMap [[texture(0)]],
    texture2d<half, access::write> opqZoneOut [[texture(1)]],
    constant uint &minAge [[buffer(0)]],
    constant uint2 &lowSize [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint zw = opqZoneOut.get_width(), zh = opqZoneOut.get_height();
    if (gid.x >= zw || gid.y >= zh) return;
    uint lw = lowSize.x, lh = lowSize.y;
    uint pw = persistMap.get_width(), ph = persistMap.get_height();
    uint x0 = gid.x * 4u, y0 = gid.y * 4u;
    uint minCount = (lw <= 1280u) ? 2u : 3u;
    uint opqCount = 0u;
    if (lw == pw && lh == ph && x0 + 3u < lw && y0 + 3u < lh) {
        float2 invP = 1.0f / float2(pw, ph);
        float thresh = (float(minAge) - 0.5f) * (1.0f / 255.0f);
        const float2 qOff[4] = {
            float2(1.0f, 1.0f), float2(3.0f, 1.0f),
            float2(1.0f, 3.0f), float2(3.0f, 3.0f)
        };
        for (uint q = 0u; q < 4u; ++q) {
            half4 g = persistMap.gather(nearestSampler, (float2(x0, y0) + qOff[q]) * invP, int2(0), component::x);
            opqCount += uint(float(g.x) >= thresh) + uint(float(g.y) >= thresh)
                      + uint(float(g.z) >= thresh) + uint(float(g.w) >= thresh);
            if (opqCount >= minCount) {
                opqZoneOut.write(half4(half(1.0), half(0.0), half(0.0), half(0.0)), gid);
                return;
            }
        }
        opqZoneOut.write(half4(half(0.0)), gid);
        return;
    }
    float2 invL = 1.0f / float2(lw, lh);
    float2 pStep = 1.0f / float2(pw, ph);
    bool subPersist = lw < pw;
    for (uint dy = 0u; dy < 4u; ++dy) {
        uint ny = min(y0 + dy, lh - 1u);
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint nx = min(x0 + dx, lw - 1u);
            float2 uv = (float2(nx, ny) + 0.5f) * invL;
            half pVal = persistMap.sample(nearestSampler, uv).r;
            if (subPersist) {
                pVal = max(pVal, persistMap.sample(nearestSampler, uv + float2(0.5f * pStep.x, 0.0f)).r);
                pVal = max(pVal, persistMap.sample(nearestSampler, uv + float2(0.0f, 0.5f * pStep.y)).r);
            }
            if (uint(fma(float(pVal), 255.0f, 0.5f)) >= minAge) {
                opqCount += 1u;
                if (opqCount >= minCount) {
                    opqZoneOut.write(half4(half(1.0), half(0.0), half(0.0), half(0.0)), gid);
                    return;
                }
            }
        }
    }
    opqZoneOut.write(half4(half(0.0)), gid);
}

// Pass 2: Threadgroup-fused r=3 active-zone culling + exact BT.2100 directional static gradients.
// Must be dispatched with uniform 16x16 threadgroups (`dispatchThreadgroups`); skips ~93% of non-HUD tiles
// without reading luma/chroma textures while preserving 0-byte diff on `opqZoneSeed`.
kernel void poolGradZoneSparseTG4x(
    texture2d<half, access::read> opqZoneRaw [[texture(0)]],
    texture2d<half, access::read> lowALuma [[texture(1)]],
    texture2d<half, access::sample> lowAChroma [[texture(2)]],
    texture2d<half, access::read> lowBLuma [[texture(3)]],
    texture2d<half, access::sample> lowBChroma [[texture(4)]],
    texture2d<half, access::write> gradZoneOut [[texture(5)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgSize [[threads_per_threadgroup]]
) {
    threadgroup atomic_uint tgAnyOpq;
    threadgroup uint8_t opqTile[22][22];
    threadgroup uint8_t opqHoriz[22][16];
    int zw = int(gradZoneOut.get_width()), zh = int(gradZoneOut.get_height());
    int2 groupBase = int2(gid) - int2(tid);
    uint tgCount = tgSize.x * tgSize.y;
    uint linearTid = tid.y * tgSize.x + tid.x;
    if (linearTid == 0u) atomic_store_explicit(&tgAnyOpq, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint8_t localAny = 0u;
    for (uint idx = linearTid; idx < 484u; idx += tgCount) {
        uint ty = idx / 22u;
        uint tx = idx - ty * 22u;
        int sx = clamp(groupBase.x + int(tx) - 3, 0, zw - 1);
        int sy = clamp(groupBase.y + int(ty) - 3, 0, zh - 1);
        uint8_t v = (opqZoneRaw.read(uint2(sx, sy)).r >= half(0.5)) ? 1u : 0u;
        opqTile[ty][tx] = v;
        localAny |= v;
    }
    if (localAny != 0u) atomic_store_explicit(&tgAnyOpq, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool inBounds = int(gid.x) < zw && int(gid.y) < zh;
    if (atomic_load_explicit(&tgAnyOpq, memory_order_relaxed) == 0u) {
        if (inBounds) gradZoneOut.write(half4(half(0.0)), gid);
        return;
    }
    for (uint idx = linearTid; idx < 352u; idx += tgCount) {
        uint ty = idx / 16u;
        uint tx = idx - ty * 16u;
        opqHoriz[ty][tx] = opqTile[ty][tx] | opqTile[ty][tx + 1u] | opqTile[ty][tx + 2u]
                         | opqTile[ty][tx + 3u] | opqTile[ty][tx + 4u] | opqTile[ty][tx + 5u] | opqTile[ty][tx + 6u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds) return;
    uint8_t active = opqHoriz[tid.y][tid.x] | opqHoriz[tid.y + 1u][tid.x] | opqHoriz[tid.y + 2u][tid.x]
                   | opqHoriz[tid.y + 3u][tid.x] | opqHoriz[tid.y + 4u][tid.x] | opqHoriz[tid.y + 5u][tid.x]
                   | opqHoriz[tid.y + 6u][tid.x];
    if (active == 0u) {
        gradZoneOut.write(half4(half(0.0)), gid);
        return;
    }
    uint lw = lowALuma.get_width(), lh = lowALuma.get_height();
    float2 invL = 1.0f / float2(lw, lh);
    uint x0 = gid.x * 4u, y0 = gid.y * 4u;
    half maxPX = half(0.0), maxNX = half(0.0), maxPY = half(0.0), maxNY = half(0.0);
    half sumAbsX = half(0.0), sumAbsY = half(0.0);
    for (uint dy = 0u; dy < 4u; ++dy) {
        uint ny = min(y0 + dy, lh - 1u);
        uint ym = (ny > 0u) ? ny - 1u : 0u;
        uint yp = (ny + 1u < lh) ? ny + 1u : lh - 1u;
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint nx = min(x0 + dx, lw - 1u);
            float2 uv = (float2(nx, ny) + 0.5f) * invL;
            half yA = saturate(nv12Luma(lowALuma.read(uint2(nx, ny)).r));
            half yB = saturate(nv12Luma(lowBLuma.read(uint2(nx, ny)).r));
            if (abs(yA - yB) >= half(0.015)) continue;
            half2 cA = lowAChroma.sample(linearSampler, uv).rg;
            half2 cB = lowBChroma.sample(linearSampler, uv).rg;
            half2 dC = abs(cA - cB) * half(255.0 / 224.0);
            if (max(dC.x, dC.y) >= half(0.018)) continue;
            uint xm = (nx > 0u) ? nx - 1u : 0u;
            uint xp = (nx + 1u < lw) ? nx + 1u : lw - 1u;
            half yAE = saturate(nv12Luma(lowALuma.read(uint2(xp, ny)).r));
            half yAW = saturate(nv12Luma(lowALuma.read(uint2(xm, ny)).r));
            half yAS = saturate(nv12Luma(lowALuma.read(uint2(nx, yp)).r));
            half yAN = saturate(nv12Luma(lowALuma.read(uint2(nx, ym)).r));
            half yBE = saturate(nv12Luma(lowBLuma.read(uint2(xp, ny)).r));
            half yBW = saturate(nv12Luma(lowBLuma.read(uint2(xm, ny)).r));
            half yBS = saturate(nv12Luma(lowBLuma.read(uint2(nx, yp)).r));
            half yBN = saturate(nv12Luma(lowBLuma.read(uint2(nx, ym)).r));
            half gAx = (yAE - yAW) * half(0.5);
            half gAy = (yAS - yAN) * half(0.5);
            half gBx = (yBE - yBW) * half(0.5);
            half gBy = (yBS - yBN) * half(0.5);
            half pxAbsX = half(0.0), pxAbsY = half(0.0);
            if (abs(gAx - gBx) < half(0.018) && abs(gAy - gBy) < half(0.018)) {
                half gx = (gAx + gBx) * half(0.5);
                half gy = (gAy + gBy) * half(0.5);
                maxPX = max(maxPX, max(gx, half(0.0)));
                maxNX = max(maxNX, max(-gx, half(0.0)));
                maxPY = max(maxPY, max(gy, half(0.0)));
                maxNY = max(maxNY, max(-gy, half(0.0)));
                pxAbsX = abs(gx);
                pxAbsY = abs(gy);
            }
            half2 sat = abs(cA - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
            if (max(sat.x, sat.y) >= half(0.04)) {
                float2 uvE = (float2(xp, ny) + 0.5f) * invL;
                float2 uvW = (float2(xm, ny) + 0.5f) * invL;
                float2 uvS = (float2(nx, yp) + 0.5f) * invL;
                float2 uvN = (float2(nx, ym) + 0.5f) * invL;
                half2 cAE = (lowAChroma.sample(linearSampler, uvE).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cAW = (lowAChroma.sample(linearSampler, uvW).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cAS = (lowAChroma.sample(linearSampler, uvS).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cAN = (lowAChroma.sample(linearSampler, uvN).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cBE = (lowBChroma.sample(linearSampler, uvE).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cBW = (lowBChroma.sample(linearSampler, uvW).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cBS = (lowBChroma.sample(linearSampler, uvS).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half2 cBN = (lowBChroma.sample(linearSampler, uvN).rg - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
                half gRAx = ((yAE + half(1.4746) * cAE.y) - (yAW + half(1.4746) * cAW.y)) * half(0.5);
                half gRAy = ((yAS + half(1.4746) * cAS.y) - (yAN + half(1.4746) * cAN.y)) * half(0.5);
                half gRBx = ((yBE + half(1.4746) * cBE.y) - (yBW + half(1.4746) * cBW.y)) * half(0.5);
                half gRBy = ((yBS + half(1.4746) * cBS.y) - (yBN + half(1.4746) * cBN.y)) * half(0.5);
                if (abs(gRAx - gRBx) < half(0.018) && abs(gRAy - gRBy) < half(0.018)) {
                    half gx = (gRAx + gRBx) * half(0.5);
                    half gy = (gRAy + gRBy) * half(0.5);
                    maxPX = max(maxPX, max(gx, half(0.0)));
                    maxNX = max(maxNX, max(-gx, half(0.0)));
                    maxPY = max(maxPY, max(gy, half(0.0)));
                    maxNY = max(maxNY, max(-gy, half(0.0)));
                    pxAbsX = max(pxAbsX, abs(gx));
                    pxAbsY = max(pxAbsY, abs(gy));
                }
                half gBAx = ((yAE + half(1.8814) * cAE.x) - (yAW + half(1.8814) * cAW.x)) * half(0.5);
                half gBAy = ((yAS + half(1.8814) * cAS.x) - (yAN + half(1.8814) * cAN.x)) * half(0.5);
                half gBBx = ((yBE + half(1.8814) * cBE.x) - (yBW + half(1.8814) * cBW.x)) * half(0.5);
                half gBBy = ((yBS + half(1.8814) * cBS.x) - (yBN + half(1.8814) * cBN.x)) * half(0.5);
                if (abs(gBAx - gBBx) < half(0.018) && abs(gBAy - gBBy) < half(0.018)) {
                    half gx = (gBAx + gBBx) * half(0.5);
                    half gy = (gBAy + gBBy) * half(0.5);
                    maxPX = max(maxPX, max(gx, half(0.0)));
                    maxNX = max(maxNX, max(-gx, half(0.0)));
                    maxPY = max(maxPY, max(gy, half(0.0)));
                    maxNY = max(maxNY, max(-gy, half(0.0)));
                    pxAbsX = max(pxAbsX, abs(gx));
                    pxAbsY = max(pxAbsY, abs(gy));
                }
            }
            sumAbsX += pxAbsX;
            sumAbsY += pxAbsY;
        }
    }
    if (sumAbsX < half(0.5) * sumAbsY) {
        maxPX = half(0.0);
        maxNX = half(0.0);
    }
    if (sumAbsY < half(0.5) * sumAbsX) {
        maxPY = half(0.0);
        maxNY = half(0.0);
    }
    gradZoneOut.write(saturate(half4(maxPX, maxNX, maxPY, maxNY)), gid);
}

// Pass 3: Fused 2D r=3 gradient dilation + SWT opposing-polarity gate with threadgroup early-exit.
// Must be dispatched with uniform 16x16 threadgroups (`dispatchThreadgroups`); eliminates `gradZoneHoriz`
// pass and texture traffic while staying bit-exact with `dilateGradH1D + gateOpqSeedsByGradV`.
kernel void gateOpqSeedsTG(
    texture2d<half, access::read> srcGrad [[texture(0)]],
    texture2d<half, access::read> srcOpqRaw [[texture(1)]],
    texture2d<half, access::write> dstOpqSeed [[texture(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgSize [[threads_per_threadgroup]]
) {
    threadgroup atomic_uint tgAnyOpq;
    threadgroup half4 gTile[22][22];
    threadgroup half4 gHoriz[22][16];
    int zw = int(dstOpqSeed.get_width()), zh = int(dstOpqSeed.get_height());
    bool inBounds = int(gid.x) < zw && int(gid.y) < zh;
    bool isOpq = inBounds && (srcOpqRaw.read(gid).r >= half(0.5));
    uint linearTid = tid.y * tgSize.x + tid.x;
    if (linearTid == 0u) atomic_store_explicit(&tgAnyOpq, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isOpq) atomic_store_explicit(&tgAnyOpq, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&tgAnyOpq, memory_order_relaxed) == 0u) {
        if (inBounds) dstOpqSeed.write(half4(half(0.0)), gid);
        return;
    }
    int2 groupBase = int2(gid) - int2(tid);
    uint tgCount = tgSize.x * tgSize.y;
    for (uint idx = linearTid; idx < 484u; idx += tgCount) {
        uint ty = idx / 22u;
        uint tx = idx - ty * 22u;
        int sx = clamp(groupBase.x + int(tx) - 3, 0, zw - 1);
        int sy = clamp(groupBase.y + int(ty) - 3, 0, zh - 1);
        gTile[ty][tx] = srcGrad.read(uint2(sx, sy));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = linearTid; idx < 352u; idx += tgCount) {
        uint ty = idx / 16u;
        uint tx = idx - ty * 16u;
        half4 acc = max(max(gTile[ty][tx], gTile[ty][tx + 1u]),
                        max(gTile[ty][tx + 2u], gTile[ty][tx + 3u]));
        acc = max(acc, max(gTile[ty][tx + 4u], max(gTile[ty][tx + 5u], gTile[ty][tx + 6u])));
        gHoriz[ty][tx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds) return;
    if (!isOpq) {
        dstOpqSeed.write(half4(half(0.0)), gid);
        return;
    }
    half4 acc = max(max(gHoriz[tid.y][tid.x], gHoriz[tid.y + 1u][tid.x]),
                    max(gHoriz[tid.y + 2u][tid.x], gHoriz[tid.y + 3u][tid.x]));
    acc = max(acc, max(gHoriz[tid.y + 4u][tid.x], max(gHoriz[tid.y + 5u][tid.x], gHoriz[tid.y + 6u][tid.x])));
    half oppGrad = max(min(acc.x, acc.y), min(acc.z, acc.w));
    dstOpqSeed.write(half4((oppGrad >= half(0.045)) ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

// Pass 4: Fused 2D separable binary mask dilation in threadgroup SRAM (radius in [0..3], uniform 16x16 tg).
// Eliminates intermediate horizontal pass (`opqZoneHoriz`) with 0-byte diff vs `dilateMask1D` H + V.
kernel void dilateMask2DTG(
    texture2d<half, access::read> srcMask [[texture(0)]],
    texture2d<half, access::write> dstMask [[texture(1)]],
    constant int &radius [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgSize [[threads_per_threadgroup]]
) {
    threadgroup uint8_t mTile[22][22];
    threadgroup uint8_t mHoriz[22][16];
    int w = int(dstMask.get_width()), h = int(dstMask.get_height());
    int r = clamp(radius, 0, 3);
    int tileW = 16 + 2 * r;
    int2 groupBase = int2(gid) - int2(tid);
    uint tgCount = tgSize.x * tgSize.y;
    uint linearTid = tid.y * tgSize.x + tid.x;
    uint totalLoad = uint(tileW * tileW);
    for (uint idx = linearTid; idx < totalLoad; idx += tgCount) {
        uint ty = idx / uint(tileW);
        uint tx = idx - ty * uint(tileW);
        int sx = clamp(groupBase.x + int(tx) - r, 0, w - 1);
        int sy = clamp(groupBase.y + int(ty) - r, 0, h - 1);
        mTile[ty][tx] = (srcMask.read(uint2(sx, sy)).r > half(0.5)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint totalH = uint(tileW * 16);
    for (uint idx = linearTid; idx < totalH; idx += tgCount) {
        uint ty = idx / 16u;
        uint tx = idx - ty * 16u;
        uint8_t acc = 0u;
        for (int k = 0; k <= 2 * r; ++k) acc |= mTile[ty][tx + uint(k)];
        mHoriz[ty][tx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    uint8_t acc = 0u;
    for (int k = 0; k <= 2 * r; ++k) acc |= mHoriz[tid.y + uint(k)][tid.x];
    dstMask.write(half4(acc != 0u ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

// Pass 6: Zone-gated fused 2D separable binary mask dilation in threadgroup SRAM (radius in [0..3],
// uniform 16x16 tg). Inspects the covering `opqZoneFinal` tile box first so ~93% of non-HUD threadgroups
// skip all `maskRaw` reads. Keeps r=1 dilation unconditional (AA stroke edge + 4:2:0 chroma halo), while
// guarding outer d=2..r dilation against actively moving high-contrast/chromatic objects (e.g. moving
// minimap border icons sliding past a static clock or frame edge) so Pre-VT does not erase adjacent icons.
kernel void dilateMask2DSparseTG(
    texture2d<half, access::read> srcMask [[texture(0)]],
    texture2d<half, access::read> opqZone [[texture(1)]],
    texture2d<half, access::write> dstMask [[texture(2)]],
    texture2d<half, access::read> lowALuma [[texture(3)]],
    texture2d<half, access::sample> lowAChroma [[texture(4)]],
    texture2d<half, access::read> lowBLuma [[texture(5)]],
    texture2d<half, access::sample> lowBChroma [[texture(6)]],
    constant int &radius [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgSize [[threads_per_threadgroup]]
) {
    threadgroup atomic_uint tgAnyZone;
    threadgroup uint8_t mTile[22][22];
    threadgroup uint8_t mHoriz[22][16];
    int w = int(dstMask.get_width()), h = int(dstMask.get_height());
    int zw = int(opqZone.get_width()), zh = int(opqZone.get_height());
    int r = clamp(radius, 0, 3);
    int2 groupBase = int2(gid) - int2(tid);
    uint tgCount = tgSize.x * tgSize.y;
    uint linearTid = tid.y * tgSize.x + tid.x;
    if (linearTid == 0u) atomic_store_explicit(&tgAnyZone, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int xMin = clamp(groupBase.x - r, 0, w - 1);
    int xMax = clamp(groupBase.x + 15 + r, 0, w - 1);
    int yMin = clamp(groupBase.y - r, 0, h - 1);
    int yMax = clamp(groupBase.y + 15 + r, 0, h - 1);
    int zx0 = clamp(int(floor(((float(xMin) + 0.5f) / float(w)) * float(zw))), 0, zw - 1);
    int zx1 = clamp(int(floor(((float(xMax) + 0.5f) / float(w)) * float(zw))), 0, zw - 1);
    int zy0 = clamp(int(floor(((float(yMin) + 0.5f) / float(h)) * float(zh))), 0, zh - 1);
    int zy1 = clamp(int(floor(((float(yMax) + 0.5f) / float(h)) * float(zh))), 0, zh - 1);
    uint zSpanX = uint(zx1 - zx0 + 1);
    uint zSpanY = uint(zy1 - zy0 + 1);
    uint zCount = zSpanX * zSpanY;
    for (uint idx = linearTid; idx < zCount; idx += tgCount) {
        uint zy = uint(zy0) + (idx / zSpanX);
        uint zx = uint(zx0) + (idx % zSpanX);
        if (opqZone.read(uint2(zx, zy)).r >= half(0.5)) {
            atomic_store_explicit(&tgAnyZone, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool inBounds = int(gid.x) < w && int(gid.y) < h;
    if (atomic_load_explicit(&tgAnyZone, memory_order_relaxed) == 0u) {
        if (inBounds) dstMask.write(half4(half(0.0)), gid);
        return;
    }

    int tileW = 16 + 2 * r;
    uint totalLoad = uint(tileW * tileW);
    for (uint idx = linearTid; idx < totalLoad; idx += tgCount) {
        uint ty = idx / uint(tileW);
        uint tx = idx - ty * uint(tileW);
        int sx = clamp(groupBase.x + int(tx) - r, 0, w - 1);
        int sy = clamp(groupBase.y + int(ty) - r, 0, h - 1);
        mTile[ty][tx] = (srcMask.read(uint2(sx, sy)).r > half(0.5)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint totalH = uint(tileW * 16);
    for (uint idx = linearTid; idx < totalH; idx += tgCount) {
        uint ty = idx / 16u;
        uint tx = idx - ty * 16u;
        uint8_t acc = 0u;
        for (int k = 0; k <= 2 * r; ++k) acc |= mTile[ty][tx + uint(k)];
        mHoriz[ty][tx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds) return;
    uint8_t acc = 0u;
    for (int k = 0; k <= 2 * r; ++k) acc |= mHoriz[tid.y + uint(k)][tid.x];
    if (acc != 0u && r >= 2) {
        // Check whether this pixel is inside the unconditional r=1 core (3x3 around srcMask == 1).
        uint cy = tid.y + uint(r);
        uint cx = tid.x + uint(r);
        uint8_t core1 = mTile[cy - 1u][cx - 1u] | mTile[cy - 1u][cx] | mTile[cy - 1u][cx + 1u]
                      | mTile[cy][cx - 1u]      | mTile[cy][cx]      | mTile[cy][cx + 1u]
                      | mTile[cy + 1u][cx - 1u] | mTile[cy + 1u][cx] | mTile[cy + 1u][cx + 1u];
        if (core1 == 0u) {
            half yA = saturate(nv12Luma(lowALuma.read(gid).r));
            half yB = saturate(nv12Luma(lowBLuma.read(gid).r));
            half dY = abs(yA - yB);
            if (dY >= half(0.08)) {
                acc = 0u;
            } else {
                float2 uv = (float2(gid) + 0.5f) / float2(w, h);
                half2 cA = lowAChroma.sample(linearSampler, uv).rg;
                half2 cB = lowBChroma.sample(linearSampler, uv).rg;
                half2 neutral = half2(half(128.0 / 255.0));
                half maxSat = max(
                    max(abs(cA.x - neutral.x), abs(cA.y - neutral.y)),
                    max(abs(cB.x - neutral.x), abs(cB.y - neutral.y))) * half(255.0 / 224.0);
                half dC = max(abs(cA.x - cB.x), abs(cA.y - cB.y)) * half(255.0 / 224.0);
                if (maxSat >= half(0.045) && (dY >= half(0.025) || dC >= half(0.025))) {
                    acc = 0u;
                }
            }
        }
    }
    dstMask.write(half4(acc != 0u ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

kernel void buildHUDInpaintMask(
    texture2d<half, access::sample> refALuma [[texture(0)]],
    texture2d<half, access::sample> refAChroma [[texture(1)]],
    texture2d<half, access::sample> refBLuma [[texture(2)]],
    texture2d<half, access::sample> refBChroma [[texture(3)]],
    texture2d<half, access::sample> persistMap [[texture(4)]],
    texture2d<half, access::sample> opqAnchorZone [[texture(5)]],
    texture2d<half, access::write> maskOut [[texture(6)]],
    constant uint &minAge [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = maskOut.get_width(), h = maskOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    if (opqAnchorZone.sample(nearestSampler, uv).r < half(0.5)) {
        maskOut.write(half4(half(0.0)), gid);
        return;
    }
    float2 pStep = 1.0f / float2(persistMap.get_width(), persistMap.get_height());
    // Sample the full 3x3 persistMap-resolution sub-footprint when building a coarser (e.g. 720p)
    // Pre-VT mask and test 0-frame instant-exit at persistMap resolution (refALuma/refBLuma) so
    // 2px 4K static HUD borders are not diluted by adjacent moving background inside a 3x3 4K texel,
    // while both opaque and translucent edges drop out immediately in 0 frames when a HUD hides.
    const float2 offs[9] = {
        float2(0.0f, 0.0f),
        float2(-0.5f * pStep.x, 0.0f), float2( 0.5f * pStep.x, 0.0f),
        float2(0.0f, -0.5f * pStep.y), float2(0.0f,  0.5f * pStep.y),
        float2(-0.5f * pStep.x, -0.5f * pStep.y), float2( 0.5f * pStep.x, -0.5f * pStep.y),
        float2(-0.5f * pStep.x,  0.5f * pStep.y), float2( 0.5f * pStep.x,  0.5f * pStep.y)
    };
    int count = (w < persistMap.get_width()) ? 9 : 1;
    bool hit = false;
    float2 refStep = 1.0f / float2(refBLuma.get_width(), refBLuma.get_height());
    for (int k = 0; k < count; ++k) {
        float2 suv = uv + offs[k];
        half4 p = persistMap.sample(nearestSampler, suv);
        uint opqAge = uint(fma(float(p.r), 255.0f, 0.5f));
        uint edgAge = uint(fma(float(p.g), 255.0f, 0.5f));
        if (edgAge >= minAge) {
            float2 rCenter = (floor(suv * float2(refBLuma.get_width(), refBLuma.get_height())) + 0.5f) * refStep;
            half gx = (saturate(nv12Luma(refBLuma.sample(nearestSampler, rCenter + float2(refStep.x, 0.0f)).r))
                     - saturate(nv12Luma(refBLuma.sample(nearestSampler, rCenter - float2(refStep.x, 0.0f)).r))) * half(0.5);
            half gy = (saturate(nv12Luma(refBLuma.sample(nearestSampler, rCenter + float2(0.0f, refStep.y)).r))
                     - saturate(nv12Luma(refBLuma.sample(nearestSampler, rCenter - float2(0.0f, refStep.y)).r))) * half(0.5);
            float mB = length(float2(gx, gy));
            if (mB >= 0.009f) {
                float refRad = (float(p.a) - 0.5f) * (2.0f * M_PI_F);
                float refCos = abs(dot(float2(gx, gy) / mB, float2(cos(refRad), sin(refRad))));
                if (refCos >= 0.85f) {
                    hit = true;
                    break;
                }
            }
        }
        if (opqAge >= minAge) {
            half yA = saturate(nv12Luma(refALuma.sample(nearestSampler, suv).r));
            half yB = saturate(nv12Luma(refBLuma.sample(nearestSampler, suv).r));
            if (abs(yA - yB) < half(0.016)) {
                half2 cA = refAChroma.sample(linearSampler, suv).rg;
                half2 cB = refBChroma.sample(linearSampler, suv).rg;
                half2 dC = abs(cA - cB) * half(255.0 / 224.0);
                if (max(dC.x, dC.y) < half(0.018)) {
                    hit = true;
                    break;
                }
            }
        }
    }
    maskOut.write(half4(hit ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

// Seeds premultiplied Pull-Push directly at half-res L1 (w/2 x h/2) from 2x2 luma + 1x1 4:2:0 chroma,
// eliminating full-res L0 rgba8Unorm allocation & ~64 MB/frame VRAM traffic (Kraus & Strengert 2007 §3.2).
kernel void seedHUDInpaintL1(
    texture2d<half, access::read> lowALuma [[texture(0)]],
    texture2d<half, access::read> lowAChroma [[texture(1)]],
    texture2d<half, access::read> lowBLuma [[texture(2)]],
    texture2d<half, access::read> lowBChroma [[texture(3)]],
    texture2d<half, access::read> dilatedMask [[texture(4)]],
    texture2d<half, access::write> seedAOut [[texture(5)]],
    texture2d<half, access::write> seedBOut [[texture(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cw = seedAOut.get_width(), ch = seedAOut.get_height();
    if (gid.x >= cw || gid.y >= ch) return;
    uint x0 = gid.x * 2u, y0 = gid.y * 2u;
    half m0 = (dilatedMask.read(uint2(x0, y0)).r > half(0.5)) ? half(0.0) : half(1.0);
    half m1 = (dilatedMask.read(uint2(x0 + 1u, y0)).r > half(0.5)) ? half(0.0) : half(1.0);
    half m2 = (dilatedMask.read(uint2(x0, y0 + 1u)).r > half(0.5)) ? half(0.0) : half(1.0);
    half m3 = (dilatedMask.read(uint2(x0 + 1u, y0 + 1u)).r > half(0.5)) ? half(0.0) : half(1.0);
    half wSum = m0 + m1 + m2 + m3;
    if (wSum > half(0.5)) {
        half invW = half(1.0) / wSum;
        half yA = (lowALuma.read(uint2(x0, y0)).r * m0
                 + lowALuma.read(uint2(x0 + 1u, y0)).r * m1
                 + lowALuma.read(uint2(x0, y0 + 1u)).r * m2
                 + lowALuma.read(uint2(x0 + 1u, y0 + 1u)).r * m3) * invW;
        half yB = (lowBLuma.read(uint2(x0, y0)).r * m0
                 + lowBLuma.read(uint2(x0 + 1u, y0)).r * m1
                 + lowBLuma.read(uint2(x0, y0 + 1u)).r * m2
                 + lowBLuma.read(uint2(x0 + 1u, y0 + 1u)).r * m3) * invW;
        half2 cA = lowAChroma.read(gid).rg;
        half2 cB = lowBChroma.read(gid).rg;
        seedAOut.write(half4(yA, cA.x, cA.y, half(1.0)), gid);
        seedBOut.write(half4(yB, cB.x, cB.y, half(1.0)), gid);
    } else {
        seedAOut.write(half4(half(0.0)), gid);
        seedBOut.write(half4(half(0.0)), gid);
    }
}

// Stamps Porter-Duff semi-transparent static HUD / thin border metadata onto `rgba8Unorm` `anchorOut`
// ONLY when Pre-VT ran on the current pair (~0.04 ms GPU, zero cost when Pre-VT is OFF):
//   .r bits 0..3 = existing static contrast anchor + persistentHUD bits
//   .r bit  4    = porterDuffValid (16u: verified translucent ring / thin static border inside dilatedMask)
//   .r bits 5..7 = 3-bit quantized transmittance m = 1 - alpha in [0, 1] when bit 4 == 1;
//                  bit 5 (32u, bit 4 == 0) marks dilatedMask fallback for native-4K thin-border lock
//                  when coarse Pull-Push background bleed rejects the 1056p Porter-Duff sign check.
//   .gba         = 0.5 * (cleanA + cleanB) in (rawY, Cb, Cr) for native 4K-sharp Porter-Duff reconstruction.
kernel void stampPorterDuffAnchor(
    texture2d<half, access::read> lowA [[texture(0)]],
    texture2d<half, access::sample> lowAChroma [[texture(1)]],
    texture2d<half, access::read> lowB [[texture(2)]],
    texture2d<half, access::sample> lowBChroma [[texture(3)]],
    texture2d<half, access::sample> cleanA [[texture(4)]],
    texture2d<half, access::sample> cleanAChroma [[texture(5)]],
    texture2d<half, access::sample> cleanB [[texture(6)]],
    texture2d<half, access::sample> cleanBChroma [[texture(7)]],
    texture2d<half, access::sample> dilatedMask [[texture(8)]],
    texture2d<half, access::read> anchorIn [[texture(9)]],
    texture2d<half, access::write> anchorOut [[texture(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = anchorOut.get_width(), h = anchorOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    uint bits = uint(fma(float(anchorIn.read(gid).r), 255.0f, 0.5f));
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    if ((bits & 8u) != 0u || dilatedMask.sample(nearestSampler, uv).r < half(0.5)) {
        anchorOut.write(half4(half(bits) * half(1.0 / 255.0), half(0.0), half(0.5), half(0.5)), gid);
        return;
    }
    half rawCleanAY = cleanA.sample(linearSampler, uv).r;
    half rawCleanBY = cleanB.sample(linearSampler, uv).r;
    half2 cleanAC = cleanAChroma.sample(linearSampler, uv).rg;
    half2 cleanBC = cleanBChroma.sample(linearSampler, uv).rg;
    half avgCleanY = half(0.5) * (rawCleanAY + rawCleanBY);
    half2 avgCleanC = half(0.5) * (cleanAC + cleanBC);

    half yA = saturate(nv12Luma(lowA.read(gid).r));
    half yB = saturate(nv12Luma(lowB.read(gid).r));
    half bA = saturate(nv12Luma(rawCleanAY));
    half bB = saturate(nv12Luma(rawCleanBY));
    half dYA = yA - bA;
    half dYB = yB - bB;
    half2 cA = lowAChroma.sample(linearSampler, uv).rg;
    half2 cB = lowBChroma.sample(linearSampler, uv).rg;
    half2 dCA = (cA - cleanAC) * half(255.0 / 224.0);
    half2 dCB = (cB - cleanBC) * half(255.0 / 224.0);

    half dI = yB - yA;
    half dB = bB - bA;
    bool isStaticThin = abs(dI) < half(0.015)
        && max(abs(cA.x - cB.x), abs(cA.y - cB.y)) * half(255.0 / 224.0) < half(0.018);
    bool lumaSameSign = (dYA * dYB > half(0.0)) && (min(abs(dYA), abs(dYB)) >= half(0.014));
    bool cbSameSign = (dCA.x * dCB.x > half(0.0)) && (min(abs(dCA.x), abs(dCB.x)) >= half(0.018));
    bool crSameSign = (dCA.y * dCB.y > half(0.0)) && (min(abs(dCA.y), abs(dCB.y)) >= half(0.018));
    // Porter-Duff physics invariant: |I_B - I_A| = (1 - a)|B_B - B_A| <= |dB| + eps; also accept
    // strong same-sign persistent offsets (min(|dYA|, |dYB|) >= 0.035) moving in the same temporal
    // direction as Pull-Push (dI * dB >= 0) when Pull-Push smooths away a narrow shadow beneath a
    // translucent HUD track (underestimating |dB| relative to true |B_B - B_A|).
    bool strongPersistentOffset = lumaSameSign
        && (min(abs(dYA), abs(dYB)) >= half(0.035))
        && ((dI * dB >= half(0.0)) || abs(dB) < half(0.025));
    bool attenuated = (abs(dI) <= max(abs(dB) * half(0.92), half(0.015)) + half(0.012))
        || strongPersistentOffset;

    if (isStaticThin || ((lumaSameSign || cbSameSign || crSameSign) && attenuated)) {
        float m = 1.0f;
        if (isStaticThin) {
            m = 0.0f;
        } else if (abs(float(dB)) >= 0.025f && (float(dI) * float(dB) >= 0.0f)) {
            float wSlope = smoothstep(0.025f, 0.055f, abs(float(dB)));
            float mEst = clamp(float(dI) / float(dB), 0.0f, 1.0f);
            m = mix(1.0f, mEst, wSlope);
        }
        uint mQ = uint(clamp(round(m * 7.0f), 0.0f, 7.0f));
        bits |= 16u | (mQ << 5);
    } else {
        bits |= 32u;
    }
    anchorOut.write(half4(half(bits) * half(1.0 / 255.0), avgCleanY, avgCleanC.x, avgCleanC.y), gid);
}

// Fused A+B Pull-Push downsample (halves dispatch count & barriers across pyramid levels).
kernel void pullPushDownPair(
    texture2d<half, access::read> fineA [[texture(0)]],
    texture2d<half, access::write> coarseA [[texture(1)]],
    texture2d<half, access::read> fineB [[texture(2)]],
    texture2d<half, access::write> coarseB [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cw = coarseA.get_width(), ch = coarseA.get_height();
    if (gid.x >= cw || gid.y >= ch) return;
    uint fw = fineA.get_width(), fh = fineA.get_height();
    uint x0 = min(gid.x * 2u, fw - 1u), x1 = min(gid.x * 2u + 1u, fw - 1u);
    uint y0 = min(gid.y * 2u, fh - 1u), y1 = min(gid.y * 2u + 1u, fh - 1u);
    half4 a0 = fineA.read(uint2(x0, y0));
    half4 a1 = fineA.read(uint2(x1, y0));
    half4 a2 = fineA.read(uint2(x0, y1));
    half4 a3 = fineA.read(uint2(x1, y1));
    half wA = a0.a + a1.a + a2.a + a3.a;
    if (wA > half(1e-4)) {
        coarseA.write(half4((a0.rgb + a1.rgb + a2.rgb + a3.rgb) / wA, half(1.0)), gid);
    } else {
        coarseA.write(half4(half(0.0)), gid);
    }
    half4 b0 = fineB.read(uint2(x0, y0));
    half4 b1 = fineB.read(uint2(x1, y0));
    half4 b2 = fineB.read(uint2(x0, y1));
    half4 b3 = fineB.read(uint2(x1, y1));
    half wB = b0.a + b1.a + b2.a + b3.a;
    if (wB > half(1e-4)) {
        coarseB.write(half4((b0.rgb + b1.rgb + b2.rgb + b3.rgb) / wB, half(1.0)), gid);
    } else {
        coarseB.write(half4(half(0.0)), gid);
    }
}

// Fused A+B Pull-Push upsample with exact premultiplied harmonic normalization (c.rgb / c.a).
kernel void pullPushUpPair(
    texture2d<half, access::read> fineA [[texture(0)]],
    texture2d<half, access::sample> coarseA [[texture(1)]],
    texture2d<half, access::write> outA [[texture(2)]],
    texture2d<half, access::read> fineB [[texture(3)]],
    texture2d<half, access::sample> coarseB [[texture(4)]],
    texture2d<half, access::write> outB [[texture(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint fw = outA.get_width(), fh = outA.get_height();
    if (gid.x >= fw || gid.y >= fh) return;
    float2 uv = (float2(gid) + 0.5f) / float2(fw, fh);
    half4 fA = fineA.read(gid);
    if (fA.a >= half(0.99)) {
        outA.write(fA, gid);
    } else {
        half4 cA = coarseA.sample(linearSampler, uv);
        outA.write((cA.a > half(1e-4)) ? half4(cA.rgb / cA.a, half(1.0)) : half4(half(0.0)), gid);
    }
    half4 fB = fineB.read(gid);
    if (fB.a >= half(0.99)) {
        outB.write(fB, gid);
    } else {
        half4 cB = coarseB.sample(linearSampler, uv);
        outB.write((cB.a > half(1e-4)) ? half4(cB.rgb / cB.a, half(1.0)) : half4(half(0.0)), gid);
    }
}

// Fused single-pass half-res NV12 finalize for BOTH cleanA & cleanB (writes 2x2 Y + 1x1 UV per thread):
// ~97% unmasked blocks copy original luma/chroma directly with zero pushedL1 samples!
kernel void finalizeHUDInpaintPair(
    texture2d<half, access::read> lowALuma [[texture(0)]],
    texture2d<half, access::read> lowAChroma [[texture(1)]],
    texture2d<half, access::read> lowBLuma [[texture(2)]],
    texture2d<half, access::read> lowBChroma [[texture(3)]],
    texture2d<half, access::read> dilatedMask [[texture(4)]],
    texture2d<half, access::sample> pushedA [[texture(5)]],
    texture2d<half, access::sample> pushedB [[texture(6)]],
    texture2d<half, access::write> outAY [[texture(7)]],
    texture2d<half, access::write> outAC [[texture(8)]],
    texture2d<half, access::write> outBY [[texture(9)]],
    texture2d<half, access::write> outBC [[texture(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cw = outAC.get_width(), ch = outAC.get_height();
    if (gid.x >= cw || gid.y >= ch) return;
    uint x0 = gid.x * 2u, y0 = gid.y * 2u;
    uint2 p00 = uint2(x0, y0), p10 = uint2(x0 + 1u, y0);
    uint2 p01 = uint2(x0, y0 + 1u), p11 = uint2(x0 + 1u, y0 + 1u);
    half m0 = (dilatedMask.read(p00).r > half(0.5)) ? half(0.0) : half(1.0);
    half m1 = (dilatedMask.read(p10).r > half(0.5)) ? half(0.0) : half(1.0);
    half m2 = (dilatedMask.read(p01).r > half(0.5)) ? half(0.0) : half(1.0);
    half m3 = (dilatedMask.read(p11).r > half(0.5)) ? half(0.0) : half(1.0);
    half wSum = m0 + m1 + m2 + m3;
    if (wSum >= half(3.99)) {
        outAY.write(half4(lowALuma.read(p00).r, half(0.0), half(0.0), half(1.0)), p00);
        outAY.write(half4(lowALuma.read(p10).r, half(0.0), half(0.0), half(1.0)), p10);
        outAY.write(half4(lowALuma.read(p01).r, half(0.0), half(0.0), half(1.0)), p01);
        outAY.write(half4(lowALuma.read(p11).r, half(0.0), half(0.0), half(1.0)), p11);
        outBY.write(half4(lowBLuma.read(p00).r, half(0.0), half(0.0), half(1.0)), p00);
        outBY.write(half4(lowBLuma.read(p10).r, half(0.0), half(0.0), half(1.0)), p10);
        outBY.write(half4(lowBLuma.read(p01).r, half(0.0), half(0.0), half(1.0)), p01);
        outBY.write(half4(lowBLuma.read(p11).r, half(0.0), half(0.0), half(1.0)), p11);
        half2 cA = lowAChroma.read(gid).rg;
        half2 cB = lowBChroma.read(gid).rg;
        outAC.write(half4(cA.x, cA.y, half(0.0), half(1.0)), gid);
        outBC.write(half4(cB.x, cB.y, half(0.0), half(1.0)), gid);
        return;
    }
    float2 invFull = 1.0f / float2(cw * 2u, ch * 2u);
    uint2 pts[4] = { p00, p10, p01, p11 };
    half ms[4] = { m0, m1, m2, m3 };
    for (int k = 0; k < 4; ++k) {
        if (ms[k] > half(0.5)) {
            outAY.write(half4(lowALuma.read(pts[k]).r, half(0.0), half(0.0), half(1.0)), pts[k]);
            outBY.write(half4(lowBLuma.read(pts[k]).r, half(0.0), half(0.0), half(1.0)), pts[k]);
        } else {
            float2 puv = (float2(pts[k]) + 0.5f) * invFull;
            half4 fA = pushedA.sample(linearSampler, puv);
            half4 fB = pushedB.sample(linearSampler, puv);
            half yA = (fA.a > half(1e-4)) ? (fA.r / fA.a) : half(16.0 / 255.0);
            half yB = (fB.a > half(1e-4)) ? (fB.r / fB.a) : half(16.0 / 255.0);
            outAY.write(half4(yA, half(0.0), half(0.0), half(1.0)), pts[k]);
            outBY.write(half4(yB, half(0.0), half(0.0), half(1.0)), pts[k]);
        }
    }
    float2 uvC = (float2(gid) + 0.5f) / float2(cw, ch);
    half4 cFA = pushedA.sample(linearSampler, uvC);
    half4 cFB = pushedB.sample(linearSampler, uvC);
    half2 uvA = (cFA.a > half(1e-4)) ? (cFA.gb / cFA.a) : half2(half(128.0 / 255.0));
    half2 uvB = (cFB.a > half(1e-4)) ? (cFB.gb / cFB.a) : half2(half(128.0 / 255.0));
    if (wSum > half(0.5)) {
        uvA = mix(uvA, lowAChroma.read(gid).rg, wSum * half(0.25));
        uvB = mix(uvB, lowBChroma.read(gid).rg, wSum * half(0.25));
    }
    outAC.write(half4(uvA.x, uvA.y, half(0.0), half(1.0)), gid);
    outBC.write(half4(uvB.x, uvB.y, half(0.0), half(1.0)), gid);
}
