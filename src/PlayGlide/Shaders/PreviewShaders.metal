#include "HybridCommon.h"
struct SourceUniforms {
    float4 fitRect;
    float4 fitMax;
    float4 uvRect;
    float4 clampRect;
    float4 flags;
};
struct PreviewUniforms {
    SourceUniforms primary;
    SourceUniforms original;
    float4 split;
    float4 post;
};
struct HybridPreviewUniforms {
    SourceUniforms primary;
    float4 split;
    float4 offsets;
    float4 weights;
    float4 post;
};
constant bool previewHasMotion [[function_constant(0)]];
constant bool previewHasForwardMotion [[function_constant(1)]];
constant bool previewSampleMid [[function_constant(2)]];
constant bool previewUseSpec [[function_constant(3)]];
constant bool previewSpecCompare [[function_constant(4)]];
constant bool previewSpecWindowAA [[function_constant(5)]];
constant bool previewSpecHasRCAS [[function_constant(6)]];
constant uint previewSpecHDRMode [[function_constant(7)]];
constant uint previewSpecColorMode [[function_constant(8)]];
constant bool previewSpecPrimaryIsNV12 [[function_constant(9)]];
constant bool previewSpecHDR10Deband [[function_constant(11)]];
constant bool previewSpecDitherEnabled [[function_constant(14)]];
constant bool previewSpecSpatialMovingDetail [[function_constant(18)]];
constant bool previewSpecIdentityLow [[function_constant(21)]];
constant bool previewSpecVTBorderGuard [[function_constant(26)]];
constant bool previewSpecSameMotionLowSize [[function_constant(27)]];
constant bool previewHasAnchorMap [[function_constant(28)]];
constant bool previewChromaticRescue [[function_constant(29)]];
constant bool previewSpecChromaJBU [[function_constant(30)]];
constant bool previewUseExtSpec [[function_constant(31)]];
constant bool previewSpecPreVTApplied [[function_constant(32)]];
constant bool previewSpecExactPhase [[function_constant(33)]];
constant bool previewSpecHasCAS [[function_constant(34)]];
constant bool previewSpecRCASHDRTextGuard [[function_constant(35)]];
constant bool previewSpecTPDFDither [[function_constant(36)]];
constant bool previewSpecSmoothEnhancedHDR [[function_constant(37)]];
constant bool previewChromaticRescueActive = previewSampleMid &&
    (is_function_constant_defined(previewChromaticRescue) ? previewChromaticRescue : false);
struct PreviewVertex {
    float4 position [[position]];
};
static constexpr sampler previewSampler(coord::normalized, address::clamp_to_edge, filter::linear);
static constexpr sampler previewNearestSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
vertex PreviewVertex previewVertex(uint vid [[vertex_id]]) {
    constexpr float2 positions[3] = {
        float2(-1.0f, -1.0f),
        float2(3.0f, -1.0f),
        float2(-1.0f, 3.0f)
    };
    PreviewVertex out;
    out.position = float4(positions[vid], 0.0f, 1.0f);
    return out;
}
static inline float3 rec709ToSRGBF32(float3 value) {
    float3 v = clamp(value, 0.0f, 1.0f);
    // Match macOS CGColorSpace.itur_709 (BT.1886 gamma 2.4) -> sRGB to <= 1/255 across 0..255.
    float3 low = 12.92f * powr(v, 2.4f);
    float3 high = fma(1.055f, v, -0.055f);
    return saturate(select(high, low, v <= 0.0906066f));
}
static inline half3 rec709ToSRGB(half3 value) {
    return half3(rec709ToSRGBF32(float3(value)));
}
static inline float3 encodeSDRToBT2020PQF32(float3 rgb, bool fromRec709) {
    float3 v = clamp(rgb, 0.0f, 1.0f);
    float3 lin709;
    if (fromRec709) {
        lin709 = powr(v, float3(2.4f));
    } else {
        float3 low = v * (1.0f / 12.92f);
        float3 high = powr((v + 0.055f) * (1.0f / 1.055f), float3(2.4f));
        lin709 = select(high, low, v <= 0.04045f);
    }
    // ITU-R BT.2087 Rec.709 -> BT.2020 linear primaries scaled to 100-nit reference white / 10000 nits.
    float3 lin2020 = float3(
        dot(lin709, float3(0.6274039f, 0.3292830f, 0.0433131f)),
        dot(lin709, float3(0.0690973f, 0.9195404f, 0.0113623f)),
        dot(lin709, float3(0.0163914f, 0.0880133f, 0.8955953f)));
    float3 y = max(lin2020, 0.0f) * 0.01f;
    constexpr float m1 = 0.1593017578125f;
    constexpr float m2 = 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    float3 ym1 = powr(y, float3(m1));
    float3 pq = powr((c1 + c2 * ym1) / (1.0f + c3 * ym1), float3(m2));
    return saturate(select(pq, float3(0.0f), y <= 0.0f));
}
static inline half3 encodeSDRToBT2020PQ(half3 rgb, bool fromRec709) {
    return half3(encodeSDRToBT2020PQF32(float3(rgb), fromRec709));
}
static inline float3 decodeBT2020PQToSRGBF32(float3 pqRGB) {
    float3 v = clamp(pqRGB, 0.0f, 1.0f);
    constexpr float invM1 = 1.0f / 0.1593017578125f;
    constexpr float invM2 = 1.0f / 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    float3 p = powr(v, float3(invM2));
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    // Normalize ST.2084 linear luminance to ITU-R BT.2408 203-nit SDR reference white.
    float3 lin2020 = powr(num / den, float3(invM1)) * (10000.0f / 203.0f);
    float y = dot(lin2020, float3(0.2627f, 0.6780f, 0.0593f));
    if (y > 0.75f) {
        float yKnee = 0.75f + 0.25f * (y - 0.75f) / (0.25f + (y - 0.75f));
        lin2020 *= yKnee / y;
    }
    // Linear BT.2020 -> Rec.709 / sRGB primaries, then sRGB OETF.
    float3 lin709 = saturate(float3(
        dot(lin2020, float3(1.6604910f, -0.5876411f, -0.0728499f)),
        dot(lin2020, float3(-0.1245505f, 1.1328999f, -0.0083494f)),
        dot(lin2020, float3(-0.0181508f, -0.1005789f, 1.1187297f))));
    float3 low = lin709 * 12.92f;
    float3 high = fma(1.055f, powr(lin709, float3(1.0f / 2.4f)), -0.055f);
    return saturate(select(high, low, lin709 <= 0.0031308f));
}
static inline float pqEOTF1F32(float pq) {
    float v = clamp(pq, 0.0f, 1.0f);
    constexpr float invM1 = 1.0f / 0.1593017578125f;
    constexpr float invM2 = 1.0f / 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    float p = powr(v, invM2);
    float num = max(p - c1, 0.0f);
    float den = max(c2 - c3 * p, 1e-6f);
    return powr(num / den, invM1);
}
static inline float3 decodeBT2020PQToSRGBBT2390F32(float3 pqRGB) {
    float3 v = clamp(pqRGB, 0.0f, 1.0f);
    constexpr float invM1 = 1.0f / 0.1593017578125f;
    constexpr float invM2 = 1.0f / 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    // ITU-R BT.2390-11 §5.4.1 Hermite EETF (LW = 1000 nits, Lmax = 203 nits BT.2408).
    constexpr float pqLW = 0.75182710f;
    constexpr float maxLum = 0.77237055f;
    constexpr float ks = 0.65855583f;
    float m = max(v.x, max(v.y, v.z));
    float e1 = saturate(m * (1.0f / pqLW));
    float g = 1.0f;
    if (e1 > ks) {
        float t = saturate((e1 - ks) * (1.0f / (1.0f - ks)));
        float t2 = t * t;
        float t3 = t2 * t;
        float p = fma(2.0f * t3 - 3.0f * t2 + 1.0f, ks,
            fma(t3 - 2.0f * t2 + t, 1.0f - ks, (-2.0f * t3 + 3.0f * t2) * maxLum));
        float m2 = p * pqLW;
        float e = pqEOTF1F32(m);
        g = (e > 1e-7f) ? (pqEOTF1F32(m2) / e) : 1.0f;
    }
    float3 p = powr(v, float3(invM2));
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    float3 lin2020 = powr(num / den, float3(invM1)) * (g * (10000.0f / 203.0f));
    float3 lin709 = float3(
        dot(lin2020, float3(1.6604910f, -0.5876411f, -0.0728499f)),
        dot(lin2020, float3(-0.1245505f, 1.1328999f, -0.0083494f)),
        dot(lin2020, float3(-0.0181508f, -0.1005789f, 1.1187297f)));
    // Analytical Y709-anchored constant-hue ray-to-cube Rec.709 gamut clip.
    float y = saturate(dot(lin709, float3(0.2126f, 0.7152f, 0.0722f)));
    float3 d = lin709 - y;
    float3 negT = select(float3(1e9f), (-y) / min(d, float3(-1e-7f)), d < -1e-7f);
    float3 posT = select(float3(1e9f), (1.0f - y) / max(d, float3(1e-7f)), d > 1e-7f);
    float tClip = min(1.0f, min(min(negT.x, min(negT.y, negT.z)), min(posT.x, min(posT.y, posT.z))));
    float3 mapped709 = saturate(fma(d, tClip, y));
    float3 low = mapped709 * 12.92f;
    float3 high = fma(1.055f, powr(mapped709, float3(1.0f / 2.4f)), -0.055f);
    return saturate(select(high, low, mapped709 <= 0.0031308f));
}
static inline half3 decodeBT2020PQToSRGB(half3 pqRGB) {
    return half3(decodeBT2020PQToSRGBF32(float3(pqRGB)));
}
static inline float3 encodeSDRToLinearBT2020F32(float3 rgb, bool fromRec709) {
    float3 v = clamp(rgb, 0.0f, 1.0f);
    float3 lin709;
    if (fromRec709) {
        lin709 = powr(v, float3(2.4f));
    } else {
        float3 low = v * (1.0f / 12.92f);
        float3 high = powr((v + 0.055f) * (1.0f / 1.055f), float3(2.4f));
        lin709 = select(high, low, v <= 0.04045f);
    }
    // ITU-R BT.2087 Rec.709 -> BT.2020 linear primaries normalized to 100-nit diffuse white (1.0 = 100 nits).
    float3 lin2020 = float3(
        dot(lin709, float3(0.6274039f, 0.3292830f, 0.0433131f)),
        dot(lin709, float3(0.0690973f, 0.9195404f, 0.0113623f)),
        dot(lin709, float3(0.0163914f, 0.0880133f, 0.8955953f)));
    return max(lin2020, 0.0f);
}
static inline half3 encodeSDRToLinearBT2020(half3 rgb, bool fromRec709) {
    return half3(encodeSDRToLinearBT2020F32(float3(rgb), fromRec709));
}
static inline float3 decodeBT2020PQToLinear100F32(float3 pqRGB) {
    float3 v = clamp(pqRGB, 0.0f, 1.0f);
    constexpr float invM1 = 1.0f / 0.1593017578125f;
    constexpr float invM2 = 1.0f / 78.84375f;
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    float3 p = powr(v, float3(invM2));
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    // ST.2084 EOTF normalized to CAEDRMetadata opticalOutputScale = 100 nits (1.0 = 100 nits, 10.0 = 1000 nits).
    return min(powr(num / den, float3(invM1)) * 100.0f, float3(100.0f));
}
static inline half3 decodeBT2020PQToLinear100(half3 pqRGB) {
    return half3(decodeBT2020PQToLinear100F32(float3(pqRGB)));
}
static inline float3 finalizePreviewColorF32(float3 rgb, float colorMode) {
    if (colorMode > 7.5f) {
        return decodeBT2020PQToSRGBBT2390F32(rgb);
    }
    if (colorMode > 6.5f) {
        return encodeSDRToLinearBT2020F32(rgb, true);
    }
    if (colorMode > 5.5f) {
        return encodeSDRToLinearBT2020F32(rgb, false);
    }
    if (colorMode > 4.5f) {
        return decodeBT2020PQToLinear100F32(rgb);
    }
    if (colorMode > 3.5f) {
        return decodeBT2020PQToSRGBF32(rgb);
    }
    if (colorMode > 2.5f) {
        return encodeSDRToBT2020PQF32(rgb, true);
    }
    if (colorMode > 1.5f) {
        return encodeSDRToBT2020PQF32(rgb, false);
    }
    if (colorMode > 0.5f) {
        return rec709ToSRGBF32(rgb);
    }
    return rgb;
}
static inline half3 finalizePreviewColor(half3 rgb, float colorMode) {
    return half3(finalizePreviewColorF32(float3(rgb), colorMode));
}
static inline half3 decodeYCbCr(half y, half2 cbcr, uint hdrMode) {
    return decodeLowYCbCr(y, cbcr, hdrMode);
}
// FP32 output decode preserving exact switch orthogonality: when smoothEnhanced is false,
// enhanced HDR10 delegates to decodeLowYCbCr so PLAYGLIDE_TPDF_DITHER never shifts tone curves.
// When smoothEnhanced is true, applies C2 quartic dark-toe (K=0.12, s0=0.25, max slope 1.1875,
// Y16=0) + C1 smoothstep cBoost + exact BT.2100-2 NCL + FP32 powr(1.10f) eliminating FP16 double-steps.
static inline float3 decodeOutputYCbCrF32(half y, half2 rawChroma, uint hdrMode, bool smoothEnhanced) {
    constexpr float chromaZero = float(half(128.0 / 255.0));
    constexpr float chromaScale = 255.0f / 224.0f;
    if (hdrMode == 3u) {
        float yClamped = saturate(float(y));
        float2 c = (float2(rawChroma) - chromaZero) * chromaScale;
        return saturate(float3(
            fma(1.4746f, c.y, yClamped),
            fma(-0.5713531f, c.y, fma(-0.1645531f, c.x, yClamped)),
            fma(1.8814f, c.x, yClamped)));
    }
    if (hdrMode >= 1u) {
        if (smoothEnhanced) {
            float yPos = max(0.0f, float(y));
            float u = saturate(yPos * (1.0f / 0.12f));
            float om = 1.0f - u;
            float yAnchored = yPos * (1.0f - 0.75f * om * om * om);
            float2 c = (float2(rawChroma) - chromaZero) * chromaScale;
            float2 cBoost = c * mix(0.75f, 1.12f, smoothstep(0.0f, 1.0f, u));
            float3 rgb = saturate(float3(
                fma(1.4746f, cBoost.y, yAnchored),
                fma(-0.5713531f, cBoost.y, fma(-0.1645531f, cBoost.x, yAnchored)),
                fma(1.8814f, cBoost.x, yAnchored)));
            return saturate(powr(rgb, float3(1.10f)));
        }
        half2 cbcr = fma(rawChroma, half(255.0 / 224.0), half(-128.0 / 224.0));
        return float3(decodeLowYCbCr(y, cbcr, hdrMode));
    }
    float yf = float(y);
    float2 c = (float2(rawChroma) - chromaZero) * chromaScale;
    return saturate(float3(
        fma(1.5748f, c.y, yf),
        fma(-0.468124f, c.y, fma(-0.187324f, c.x, yf)),
        fma(1.8556f, c.x, yf)));
}
// Gradient-preserving 2-tap symmetric integer-offset luma debanding for 8-bit UVC HDR10 PQ inputs.
// Uses two L1-coherent nearest texel taps (zero bilinear edge bleed, zero trig, branchless ALU) so
// 1..2 LSB PQ quantization bands blend continuously into 10-bit output while fine text/edges (>3 LSB)
// strictly bypass.
static inline half debandHDR10LumaWithStep(
    texture2d<half, access::sample> lumaTex,
    float2 uv, float2 px, float4 clampRect, float2 texStep, half rawY, bool linearTap = false
) {
    float h0 = fract(52.9829189f * fract(dot(px, float2(0.06711056f, 0.00583715f))));
    float h1 = fract(h0 * 1.6180339f + 0.37f);
    float dx = floor(1.0f + 9.0f * h0);
    float sy = fract(h1 * 2.0f);
    float dy = floor(1.0f + 9.0f * sy) * ((h1 >= 0.5f) ? 1.0f : -1.0f);
    float2 dir = float2(dx, dy) * texStep;

    half y0 = linearTap
        ? lumaTex.sample(previewSampler, clamp(uv + dir, clampRect.xy, clampRect.zw)).r
        : lumaTex.sample(previewNearestSampler, clamp(uv + dir, clampRect.xy, clampRect.zw)).r;
    half y1 = linearTap
        ? lumaTex.sample(previewSampler, clamp(uv - dir, clampRect.xy, clampRect.zw)).r
        : lumaTex.sample(previewNearestSampler, clamp(uv - dir, clampRect.xy, clampRect.zw)).r;
    half maxDiffY = max(abs(y0 - rawY), abs(y1 - rawY));
    half wY = half(1.0) - smoothstep(half(1.8 / 255.0), half(3.2 / 255.0), maxDiffY);
    return mix(rawY, (y0 + y1) * half(0.5), wY);
}
static inline half debandHDR10Luma(
    texture2d<half, access::sample> lumaTex,
    float2 uv, float2 px, float4 clampRect, half rawY
) {
    float2 texStep = 1.0f / float2(lumaTex.get_width(), lumaTex.get_height());
    return debandHDR10LumaWithStep(lumaTex, uv, px, clampRect, texStep, rawY, false);
}
// Kopf et al. (SIGGRAPH 2007) luma-guided 2x2 Joint Bilateral 4:2:0->4:4:4 chroma upsampling
// with log-sum-exp stabilization and zero-extra-fetch C1-gated 2x2 hull-escape CCLM (He et al. 2013 / Zhang et al. 2018).
// Round 5 (Q4_fp16CCLM): 2 MSL gathers, FP16 flat-chroma early-out with bilinear passthrough (hasBilin),
// native exp2, register-minimized half4 hY4, 8x-scaled FP16 sequential Cb/Cr CCLM, and no quarter-res lowMid JBU (!identityLow).
static inline half2 sampleChromaJBU(
    texture2d<half, access::sample> lumaTex,
    texture2d<half, access::sample> chromaTex,
    float2 uv, float2 chromaOffset, float4 clampRect, half rawY,
    bool hasBilin = false, half2 bilinC = half2(0.0)
) {
    float2 cSize = float2(chromaTex.get_width(), chromaTex.get_height());
    float2 invCSize = 1.0f / cSize;
    float2 cPos = (uv + chromaOffset) * cSize;
    float2 cMin = floor(clampRect.xy * cSize) + 0.5f;
    float2 cMax = max(cMin, ceil(clampRect.zw * cSize) - 1.5f);
    float2 center = clamp(floor(cPos - 0.5f) + 0.5f, cMin, cMax);
    float2 gUV = (center + 0.5f) * invCSize;
    // MSL 6.12.2 gather order: x=(0,1), y=(1,1), z=(1,0), w=(0,0).
    half4 gCb = chromaTex.gather(previewNearestSampler, gUV, int2(0), component::x);
    half4 gCr = chromaTex.gather(previewNearestSampler, gUV, int2(0), component::y);
    half2 hMin2 = half2(
        min(min(gCb.x, gCb.y), min(gCb.z, gCb.w)),
        min(min(gCr.x, gCr.y), min(gCr.z, gCr.w)));
    half2 hMax2 = half2(
        max(max(gCb.x, gCb.y), max(gCb.z, gCb.w)),
        max(max(gCr.x, gCr.y), max(gCr.z, gCr.w)));
    half2 hSpan = hMax2 - hMin2;
    // Flat-chroma early-out BEFORE the 4 full-res 4K luma fetches: Round 4 proved -33.7% GPU overhead
    // across 5 real 4K frames with s8=0 / max10<=9 vs no-EO and 0.0014/2 LSB10 synthetic parity.
    if (max(hSpan.x, hSpan.y) <= half(1.5 / 255.0)) {
        if (hasBilin) {
            return bilinC;
        }
        float2 f = saturate(cPos - center);
        float4 ws = float4(
            (1.0f - f.x) * f.y,
            f.x * f.y,
            f.x * (1.0f - f.y),
            (1.0f - f.x) * (1.0f - f.y));
        return half2(dot(float4(gCb), ws), dot(float4(gCr), ws));
    }
    float2 baseLuma = center * invCSize - chromaOffset;
    half4 hY4 = half4(
        lumaTex.sample(previewSampler, clamp(baseLuma + float2(0.0f, invCSize.y), clampRect.xy, clampRect.zw)).r,
        lumaTex.sample(previewSampler, clamp(baseLuma + invCSize, clampRect.xy, clampRect.zw)).r,
        lumaTex.sample(previewSampler, clamp(baseLuma + float2(invCSize.x, 0.0f), clampRect.xy, clampRect.zw)).r,
        lumaTex.sample(previewSampler, clamp(baseLuma, clampRect.xy, clampRect.zw)).r);
    // Keep float + minE log-sum-exp shift (avoids FP16 noise on dark PQ gradients and exp underflow).
    // sigma = 0.03 in normalized r8Unorm luma space (~7.7/255). Use native exp2 via log2(e).
    half2 jbu;
    {
        float2 f = saturate(cPos - center);
        float4 ws = float4(
            (1.0f - f.x) * f.y,
            f.x * f.y,
            f.x * (1.0f - f.y),
            (1.0f - f.x) * (1.0f - f.y));
        constexpr float negInvSig2Log2 = -1.4426950408889634f / (0.03f * 0.03f);
        float4 e = float4(hY4) - float(rawY);
        e *= e;
        float minE = min(min(e.x, e.y), min(e.z, e.w));
        float4 w = ws * exp2((e - minE) * negInvSig2Log2);
        float wSum = dot(w, float4(1.0f));
        if (wSum > 1e-6f) {
            jbu = half2(float2(dot(float4(gCb), w), dot(float4(gCr), w)) / wSum);
        } else {
            jbu = hasBilin ? bilinC : half2(dot(float4(gCb), ws), dot(float4(gCr), ws));
        }
    }
    half yMin2 = min(min(hY4.x, hY4.y), min(hY4.z, hY4.w));
    half yMax2 = max(max(hY4.x, hY4.y), max(hY4.z, hY4.w));
    half esc = max(yMin2 - rawY, rawY - yMax2);
    if (esc <= half(0.012) || max(hSpan.x, hSpan.y) <= half(0.012)) {
        return jbu;
    }
    half meanY = half(0.25) * dot(hY4, half4(1.0));
    half4 sY = (hY4 - meanY) * half(8.0);
    half sVarY = dot(sY, sY);
    if (sVarY <= half(0.1024)) {
        return jbu;
    }
    half invVarReg = half(1.0) / (sVarY + half(0.256));
    half dY = rawY - meanY;
    half escGate = smoothstep(half(0.012), half(0.028), esc);
    half meanCb = half(0.25) * dot(gCb, half4(1.0));
    half4 sC = (gCb - meanCb) * half(8.0);
    half sCovCb = dot(sY, sC);
    half r2Cb = (sCovCb * sCovCb) / max(sVarY * dot(sC, sC), half(0.00655));
    half gateCb = smoothstep(half(0.90), half(0.98), r2Cb) * smoothstep(half(0.012), half(0.028), hSpan.x) * escGate;
    half predCb = clamp(meanCb + sCovCb * invVarReg * dY,
        max(half(16.0 / 255.0), hMin2.x - hSpan.x), min(half(240.0 / 255.0), hMax2.x + hSpan.x));
    half meanCr = half(0.25) * dot(gCr, half4(1.0));
    sC = (gCr - meanCr) * half(8.0);
    half sCovCr = dot(sY, sC);
    half r2Cr = (sCovCr * sCovCr) / max(sVarY * dot(sC, sC), half(0.00655));
    half gateCr = smoothstep(half(0.90), half(0.98), r2Cr) * smoothstep(half(0.012), half(0.028), hSpan.y) * escGate;
    half predCr = clamp(meanCr + sCovCr * invVarReg * dY,
        max(half(16.0 / 255.0), hMin2.y - hSpan.y), min(half(240.0 / 255.0), hMax2.y + hSpan.y));
    return mix(jbu, half2(predCb, predCr), half2(gateCb, gateCr));
}
static inline half3 sampleSourcePreFinalize(
    texture2d<half, access::sample> primaryTex,
    texture2d<half, access::sample> chromaTex,
    SourceUniforms src,
    float2 px,
    bool hdr10Deband = false,
    bool chromaJBU = false,
    bool useSpec = false,
    bool specWindowAA = false,
    bool specIsNV12 = false,
    uint specHDRMode = 0u
) {
    if (px.x < src.fitRect.x || px.x >= src.fitMax.x || px.y < src.fitRect.y || px.y >= src.fitMax.y) {
        return half3(0.0h);
    }
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    half3 rgb;
    uint hdrMode = useSpec ? specHDRMode : (src.flags.x > 1.5f ? uint(src.flags.x - 0.5f) : 0u);
    bool downscaleAA = useSpec ? specWindowAA : (src.fitMax.z > 0.0f);
    bool isNV12 = useSpec ? specIsNV12 : (src.flags.x > 0.5f);
    if (downscaleAA) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        if (isNV12) {
            half luma = (primaryTex.sample(previewSampler, uv0).r
                       + primaryTex.sample(previewSampler, uv1).r
                       + primaryTex.sample(previewSampler, uv2).r
                       + primaryTex.sample(previewSampler, uv3).r) * half(0.25);
            half2 chroma = (chromaTex.sample(previewSampler, uv0 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv1 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv2 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv3 + src.flags.zw).rg) * half(0.25);
            half y = fma(luma, half(255.0 / 219.0), half(-16.0 / 219.0));
            half2 cbcr = fma(chroma, half(255.0 / 224.0), half(-128.0 / 224.0));
            rgb = decodeYCbCr(y, cbcr, hdrMode);
        } else {
            rgb = (primaryTex.sample(previewSampler, uv0).rgb
                 + primaryTex.sample(previewSampler, uv1).rgb
                 + primaryTex.sample(previewSampler, uv2).rgb
                 + primaryTex.sample(previewSampler, uv3).rgb) * half(0.25);
        }
    } else if (isNV12) {
        half rawY = primaryTex.sample(previewSampler, uv).r;
        // flags.zw moves from chroma texel centers to the surface's 4:2:0 sample positions.
        half2 chroma = chromaJBU
            ? sampleChromaJBU(primaryTex, chromaTex, uv, src.flags.zw, src.clampRect, rawY)
            : chromaTex.sample(previewSampler, uv + src.flags.zw).rg;
        if (hdr10Deband && hdrMode >= 1u) {
            rawY = debandHDR10Luma(primaryTex, uv, px, src.clampRect, rawY);
        }
        half y = fma(rawY, half(255.0 / 219.0), half(-16.0 / 219.0));
        half2 cbcr = fma(chroma, half(255.0 / 224.0), half(-128.0 / 224.0));
        rgb = decodeYCbCr(y, cbcr, hdrMode);
    } else {
        rgb = primaryTex.sample(previewSampler, uv).rgb;
    }
    return rgb;
}
static inline half triangularDither(float2 px) {
    float n0 = fract(52.9829189f * fract(dot(px, float2(0.06711056f, 0.00583715f))));
    float n1 = fract(52.9829189f * fract(dot(px + float2(17.0f, 31.0f), float2(0.06711056f, 0.00583715f))));
    return half((n0 - n1) * 0.5f);
}
// Single-IGN Vlachos/Jimenez inverse-CDF 2-LSB TPDF (Lipshitz et al., JAES 1992 Theorem 1):
// avoids phase-locking of offset IGN taps, achieving ~0.0005 LSB bias and constant 0.25 LSB^2 variance.
static inline float triangularDitherTPDF(float2 px) {
    float u = fract(52.9829189f * fract(dot(px, float2(0.06711056f, 0.00583715f))));
    float r = fma(2.0f, u, -1.0f);
    return copysign(1.0f - sqrt(max(0.0f, 1.0f - abs(r))), r);
}
static inline float3 applyPreviewDitherF32(float3 rgb, float2 px, float scale) {
    float d = triangularDitherTPDF(px) * scale;
    return select(rgb, saturate(rgb + float3(d)), (rgb > 0.0f) & (rgb < 1.0f));
}
static inline float4 finalizePreviewOutput(
    half3 colorH, float colorMode, float2 px, float ditherScale, bool ditherActive,
    bool useTPDFDither, bool smoothEnhancedHDR
) {
    if (useTPDFDither || smoothEnhancedHDR) {
        float3 rgb = finalizePreviewColorF32(float3(colorH), colorMode);
        if (ditherActive && ditherScale > 0.0f) {
            rgb = useTPDFDither
                ? applyPreviewDitherF32(rgb, px, ditherScale)
                : saturate(rgb + float3(float(triangularDither(px)) * ditherScale));
        }
        return float4(rgb, 1.0f);
    }
    half3 rgb = finalizePreviewColor(colorH, colorMode);
    if (ditherActive && ditherScale > 0.0f) {
        rgb = saturate(rgb + half3(triangularDither(px) * half(ditherScale)));
    }
    return float4(float3(rgb), 1.0f);
}
static inline float4 finalizePreviewOutputF32(
    float3 colorF, float colorMode, float2 px, float ditherScale, bool ditherActive,
    bool useTPDFDither
) {
    float3 rgb = finalizePreviewColorF32(colorF, colorMode);
    if (ditherActive && ditherScale > 0.0f) {
        rgb = useTPDFDither
            ? applyPreviewDitherF32(rgb, px, ditherScale)
            : saturate(rgb + float3(float(triangularDither(px)) * ditherScale));
    }
    return float4(rgb, 1.0f);
}
static inline float4 finalizeNV12PreviewOutput(
    half y, half2 rawChroma, uint hdrMode, float colorMode, float2 px, float ditherScale,
    bool ditherActive, bool useTPDFDither, bool smoothEnhancedHDR
) {
    if (useTPDFDither || smoothEnhancedHDR) {
        float3 decoded = decodeOutputYCbCrF32(y, rawChroma, hdrMode, smoothEnhancedHDR);
        return finalizePreviewOutputF32(decoded, colorMode, px, ditherScale, ditherActive, useTPDFDither);
    }
    half2 cbcr = fma(rawChroma, half(255.0 / 224.0), half(-128.0 / 224.0));
    half3 rgb = finalizePreviewColor(decodeYCbCr(y, cbcr, hdrMode), colorMode);
    if (ditherActive && ditherScale > 0.0f) {
        rgb = saturate(rgb + half3(triangularDither(px) * half(ditherScale)));
    }
    return float4(float3(rgb), 1.0f);
}
static inline float3 sampleSourcePreFinalizeF32(
    texture2d<half, access::sample> primaryTex,
    texture2d<half, access::sample> chromaTex,
    SourceUniforms src,
    float2 px,
    bool hdr10Deband,
    bool chromaJBU,
    bool smoothEnhancedHDR,
    bool useSpec = false,
    bool specWindowAA = false,
    bool specIsNV12 = false,
    uint specHDRMode = 0u
) {
    if (px.x < src.fitRect.x || px.x >= src.fitMax.x || px.y < src.fitRect.y || px.y >= src.fitMax.y) {
        return float3(0.0f);
    }
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    uint hdrMode = useSpec ? specHDRMode : (src.flags.x > 1.5f ? uint(src.flags.x - 0.5f) : 0u);
    bool downscaleAA = useSpec ? specWindowAA : (src.fitMax.z > 0.0f);
    bool isNV12 = useSpec ? specIsNV12 : (src.flags.x > 0.5f);
    if (downscaleAA) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        if (isNV12) {
            half luma = (primaryTex.sample(previewSampler, uv0).r
                       + primaryTex.sample(previewSampler, uv1).r
                       + primaryTex.sample(previewSampler, uv2).r
                       + primaryTex.sample(previewSampler, uv3).r) * half(0.25);
            half2 chroma = (chromaTex.sample(previewSampler, uv0 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv1 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv2 + src.flags.zw).rg
                          + chromaTex.sample(previewSampler, uv3 + src.flags.zw).rg) * half(0.25);
            half y = fma(luma, half(255.0 / 219.0), half(-16.0 / 219.0));
            return decodeOutputYCbCrF32(y, chroma, hdrMode, smoothEnhancedHDR);
        }
        return float3((primaryTex.sample(previewSampler, uv0).rgb
                     + primaryTex.sample(previewSampler, uv1).rgb
                     + primaryTex.sample(previewSampler, uv2).rgb
                     + primaryTex.sample(previewSampler, uv3).rgb) * half(0.25));
    } else if (isNV12) {
        half rawY = primaryTex.sample(previewSampler, uv).r;
        half2 chroma = chromaJBU
            ? sampleChromaJBU(primaryTex, chromaTex, uv, src.flags.zw, src.clampRect, rawY)
            : chromaTex.sample(previewSampler, uv + src.flags.zw).rg;
        if (hdr10Deband && hdrMode >= 1u) {
            rawY = debandHDR10Luma(primaryTex, uv, px, src.clampRect, rawY);
        }
        half y = fma(rawY, half(255.0 / 219.0), half(-16.0 / 219.0));
        return decodeOutputYCbCrF32(y, chroma, hdrMode, smoothEnhancedHDR);
    }
    return float3(primaryTex.sample(previewSampler, uv).rgb);
}
// 5-tap overshoot-clamped RCAS with high-contrast static-text guard (zero ringing, zero white halos).
static inline half previewRCASLuma(half3 rgb, bool bt2020) {
    return bt2020 ? dot(rgb, half3(0.2627, 0.6780, 0.0593))
                  : dot(rgb, half3(0.2126, 0.7152, 0.0722));
}
static inline half3 previewApplyRCAS(
    half3 c, half3 n, half3 s, half3 e, half3 w, half strength, bool bt2020, bool hdrTextGuard = false
) {
    half lC = previewRCASLuma(c, bt2020);
    half lN = previewRCASLuma(n, bt2020);
    half lS = previewRCASLuma(s, bt2020);
    half lE = previewRCASLuma(e, bt2020);
    half lW = previewRCASLuma(w, bt2020);
    half lMin = min(lC, min(min(lN, lS), min(lE, lW)));
    half lMax = max(lC, max(max(lN, lS), max(lE, lW)));
    half contrast = lMax - lMin;
    // ITU-R BT.2100-2 Table 4 + BT.2408-7 Table 1: 203-nit HDR graphics white = PQ 0.5807,
    // scaling SDR textGuard [0.55, 0.75] symmetrically to [0.32, 0.44] in PQ code space.
    half guardLo = (bt2020 && hdrTextGuard) ? half(0.32) : half(0.55);
    half guardHi = (bt2020 && hdrTextGuard) ? half(0.44) : half(0.75);
    half textGuard = half(1.0) - smoothstep(guardLo, guardHi, contrast);
    half amp = clamp(min(lMin, half(1.0) - lMax) / max(lMax, half(1e-4)), half(0.0), half(1.0));
    half lobe = -half(0.1875) * strength * sqrt(amp) * textGuard;
    half3 out = (c + lobe * (n + s + e + w)) / (half(1.0) + half(4.0) * lobe);
    half3 rgbMin = min(c, min(min(n, s), min(e, w)));
    half3 rgbMax = max(c, max(max(n, s), max(e, w)));
    return clamp(out, rgbMin, rgbMax);
}
static inline half previewApplyLumaRCAS(
    half c, half n, half s, half e, half w, half strength, bool hdrTextGuard = false
) {
    half lMin = min(c, min(min(n, s), min(e, w)));
    half lMax = max(c, max(max(n, s), max(e, w)));
    half contrast = lMax - lMin;
    half guardLo = hdrTextGuard ? half(0.32) : half(0.55);
    half guardHi = hdrTextGuard ? half(0.44) : half(0.75);
    half textGuard = half(1.0) - smoothstep(guardLo, guardHi, contrast);
    half amp = clamp(min(lMin, half(1.0) - lMax) / max(lMax, half(1e-4)), half(0.0), half(1.0));
    half lobe = -half(0.1875) * strength * sqrt(amp) * textGuard;
    return clamp((c + lobe * (n + s + e + w)) / (half(1.0) + half(4.0) * lobe), lMin, lMax);
}
// Single-pass NV12 JBU chroma + luma-only RCAS (reduces RCAS+JBU from 5x to 1x chroma upsample
// and matches previewHybridFragment's luma-only RCAS path).
static inline half3 sampleNV12ChromaJBUWithLumaRCAS(
    texture2d<half, access::sample> primaryTex,
    texture2d<half, access::sample> chromaTex,
    SourceUniforms src,
    float2 px,
    half rcasStrength,
    bool hdr10Deband,
    bool rcasHDRTextGuard,
    uint hdrMode
) {
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    float2 pxUVStep = src.fitRect.zw * src.uvRect.zw;
    half rawY = primaryTex.sample(previewSampler, uv).r;
    half2 chroma = sampleChromaJBU(primaryTex, chromaTex, uv, src.flags.zw, src.clampRect, rawY);
    half yDeb = (hdr10Deband && hdrMode >= 1u)
        ? debandHDR10Luma(primaryTex, uv, px, src.clampRect, rawY)
        : rawY;
    half y = saturate(nv12Luma(yDeb));
    half yN = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r));
    half yS = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r));
    half yE = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r));
    half yW = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r));
    y = previewApplyLumaRCAS(y, yN, yS, yE, yW, rcasStrength, (hdrMode >= 1u) && rcasHDRTextGuard);
    half2 cbcr = fma(chroma, half(255.0 / 224.0), half(-128.0 / 224.0));
    return decodeYCbCr(y, cbcr, hdrMode);
}
static inline float3 sampleNV12ChromaJBUWithLumaRCASF32(
    texture2d<half, access::sample> primaryTex,
    texture2d<half, access::sample> chromaTex,
    SourceUniforms src,
    float2 px,
    half rcasStrength,
    bool hdr10Deband,
    bool rcasHDRTextGuard,
    uint hdrMode,
    bool smoothEnhancedHDR
) {
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    float2 pxUVStep = src.fitRect.zw * src.uvRect.zw;
    half rawY = primaryTex.sample(previewSampler, uv).r;
    half2 chroma = sampleChromaJBU(primaryTex, chromaTex, uv, src.flags.zw, src.clampRect, rawY);
    half yDeb = (hdr10Deband && hdrMode >= 1u)
        ? debandHDR10Luma(primaryTex, uv, px, src.clampRect, rawY)
        : rawY;
    half y = saturate(nv12Luma(yDeb));
    half yN = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r));
    half yS = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r));
    half yE = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r));
    half yW = saturate(nv12Luma(primaryTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r));
    y = previewApplyLumaRCAS(y, yN, yS, yE, yW, rcasStrength, (hdrMode >= 1u) && rcasHDRTextGuard);
    return decodeOutputYCbCrF32(y, chroma, hdrMode, smoothEnhancedHDR);
}
fragment float4 previewFragment(
    PreviewVertex in [[stage_in]],
    texture2d<half, access::sample> primaryTex [[texture(0)]],
    texture2d<half, access::sample> primaryChroma [[texture(1)]],
    texture2d<half, access::sample> originalTex [[texture(2)]],
    texture2d<half, access::sample> originalChroma [[texture(3)]],
    constant PreviewUniforms &uniforms [[buffer(0)]]
) {
    float2 px = in.position.xy;
    uint postFlags = uint(uniforms.post.y + 0.5f);
    bool hdr10Deband = previewUseSpec ? previewSpecHDR10Deband : ((postFlags & 2u) != 0u);
    bool rcasHDRTextGuard = (postFlags & 4u) != 0u;
    bool chromaJBU = previewUseSpec ? previewSpecChromaJBU : ((postFlags & 8u) != 0u);
    bool useTPDFDither = previewUseSpec ? previewSpecTPDFDither : ((postFlags & 32u) != 0u);
    bool smoothEnhancedHDR = previewUseSpec ? previewSpecSmoothEnhancedHDR : ((postFlags & 64u) != 0u);
    bool useOriginal = (!previewUseSpec || previewSpecCompare) && uniforms.split.x > 0.5f && px.x < uniforms.split.y;
    SourceUniforms activeSrc = useOriginal ? uniforms.original : uniforms.primary;
    bool sampleSpec = previewUseSpec && !previewSpecCompare;
    bool inBounds = px.x >= activeSrc.fitRect.x && px.x < activeSrc.fitMax.x
        && px.y >= activeSrc.fitRect.y && px.y < activeSrc.fitMax.y;
    bool activeIsNV12 = sampleSpec ? previewSpecPrimaryIsNV12 : (activeSrc.flags.x > 0.5f);
    bool activeWindowAA = sampleSpec ? previewSpecWindowAA : (activeSrc.fitMax.z > 0.0f);
    uint activeHDRMode = sampleSpec ? previewSpecHDRMode : (activeSrc.flags.x > 1.5f ? uint(activeSrc.flags.x - 0.5f) : 0u);
    float colorMode = sampleSpec ? float(previewSpecColorMode) : activeSrc.flags.y;
    bool ditherActive = !previewUseSpec || previewSpecDitherEnabled;
    if (useTPDFDither || smoothEnhancedHDR) {
        float3 rgbF;
        if ((!previewUseSpec || previewSpecHasRCAS) && uniforms.post.x > 0.001f && chromaJBU
            && inBounds && activeIsNV12 && !activeWindowAA) {
            rgbF = useOriginal
                ? sampleNV12ChromaJBUWithLumaRCASF32(
                    originalTex, originalChroma, activeSrc, px, half(uniforms.post.x),
                    hdr10Deband, rcasHDRTextGuard, activeHDRMode, smoothEnhancedHDR)
                : sampleNV12ChromaJBUWithLumaRCASF32(
                    primaryTex, primaryChroma, activeSrc, px, half(uniforms.post.x),
                    hdr10Deband, rcasHDRTextGuard, activeHDRMode, smoothEnhancedHDR);
        } else {
            rgbF = useOriginal
                ? sampleSourcePreFinalizeF32(
                    originalTex, originalChroma, activeSrc, px, hdr10Deband, chromaJBU, smoothEnhancedHDR)
                : sampleSourcePreFinalizeF32(
                    primaryTex, primaryChroma, activeSrc, px, hdr10Deband, chromaJBU, smoothEnhancedHDR,
                    sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
            if ((!previewUseSpec || previewSpecHasRCAS) && uniforms.post.x > 0.001f && inBounds) {
                half3 n = half3(useOriginal
                    ? sampleSourcePreFinalizeF32(originalTex, originalChroma, activeSrc, px + float2(0.0f, -1.0f), false, chromaJBU, smoothEnhancedHDR)
                    : sampleSourcePreFinalizeF32(
                        primaryTex, primaryChroma, activeSrc, px + float2(0.0f, -1.0f), false, chromaJBU, smoothEnhancedHDR,
                        sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode));
                half3 s = half3(useOriginal
                    ? sampleSourcePreFinalizeF32(originalTex, originalChroma, activeSrc, px + float2(0.0f, 1.0f), false, chromaJBU, smoothEnhancedHDR)
                    : sampleSourcePreFinalizeF32(
                        primaryTex, primaryChroma, activeSrc, px + float2(0.0f, 1.0f), false, chromaJBU, smoothEnhancedHDR,
                        sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode));
                half3 e = half3(useOriginal
                    ? sampleSourcePreFinalizeF32(originalTex, originalChroma, activeSrc, px + float2(1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR)
                    : sampleSourcePreFinalizeF32(
                        primaryTex, primaryChroma, activeSrc, px + float2(1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR,
                        sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode));
                half3 w = half3(useOriginal
                    ? sampleSourcePreFinalizeF32(originalTex, originalChroma, activeSrc, px + float2(-1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR)
                    : sampleSourcePreFinalizeF32(
                        primaryTex, primaryChroma, activeSrc, px + float2(-1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR,
                        sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode));
                bool bt2020 = activeSrc.flags.x > 1.5f || activeSrc.flags.x < -0.5f;
                rgbF = float3(previewApplyRCAS(half3(rgbF), n, s, e, w, half(uniforms.post.x), bt2020, rcasHDRTextGuard));
            }
        }
        return finalizePreviewOutputF32(rgbF, colorMode, px, uniforms.split.z, ditherActive, useTPDFDither);
    }
    half3 rgb;
    if ((!previewUseSpec || previewSpecHasRCAS) && uniforms.post.x > 0.001f && chromaJBU
        && inBounds && activeIsNV12 && !activeWindowAA) {
        rgb = useOriginal
            ? sampleNV12ChromaJBUWithLumaRCAS(
                originalTex, originalChroma, activeSrc, px, half(uniforms.post.x),
                hdr10Deband, rcasHDRTextGuard, activeHDRMode)
            : sampleNV12ChromaJBUWithLumaRCAS(
                primaryTex, primaryChroma, activeSrc, px, half(uniforms.post.x),
                hdr10Deband, rcasHDRTextGuard, activeHDRMode);
    } else {
        rgb = useOriginal
            ? sampleSourcePreFinalize(originalTex, originalChroma, activeSrc, px, hdr10Deband, chromaJBU)
            : sampleSourcePreFinalize(
                primaryTex, primaryChroma, activeSrc, px, hdr10Deband, chromaJBU,
                sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
        if ((!previewUseSpec || previewSpecHasRCAS) && uniforms.post.x > 0.001f && inBounds) {
            half3 n = useOriginal
                ? sampleSourcePreFinalize(originalTex, originalChroma, activeSrc, px + float2(0.0f, -1.0f), false, chromaJBU)
                : sampleSourcePreFinalize(
                    primaryTex, primaryChroma, activeSrc, px + float2(0.0f, -1.0f), false, chromaJBU,
                    sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
            half3 s = useOriginal
                ? sampleSourcePreFinalize(originalTex, originalChroma, activeSrc, px + float2(0.0f, 1.0f), false, chromaJBU)
                : sampleSourcePreFinalize(
                    primaryTex, primaryChroma, activeSrc, px + float2(0.0f, 1.0f), false, chromaJBU,
                    sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
            half3 e = useOriginal
                ? sampleSourcePreFinalize(originalTex, originalChroma, activeSrc, px + float2(1.0f, 0.0f), false, chromaJBU)
                : sampleSourcePreFinalize(
                    primaryTex, primaryChroma, activeSrc, px + float2(1.0f, 0.0f), false, chromaJBU,
                    sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
            half3 w = useOriginal
                ? sampleSourcePreFinalize(originalTex, originalChroma, activeSrc, px + float2(-1.0f, 0.0f), false, chromaJBU)
                : sampleSourcePreFinalize(
                    primaryTex, primaryChroma, activeSrc, px + float2(-1.0f, 0.0f), false, chromaJBU,
                    sampleSpec, previewSpecWindowAA, previewSpecPrimaryIsNV12, previewSpecHDRMode);
            bool bt2020 = activeSrc.flags.x > 1.5f || activeSrc.flags.x < -0.5f;
            rgb = previewApplyRCAS(rgb, n, s, e, w, half(uniforms.post.x), bt2020, rcasHDRTextGuard);
        }
    }
    rgb = finalizePreviewColor(rgb, colorMode);
    if (ditherActive && uniforms.split.z > 0.0f) {
        rgb = saturate(rgb + half3(triangularDither(px) * half(uniforms.split.z)));
    }
    return float4(float3(rgb), 1.0f);
}
static inline void sampleStaticPlane(
    texture2d<half, access::sample> lumaTex,
    texture2d<half, access::sample> chromaTex,
    float2 uv, float2 chromaOffset, SourceUniforms src, bool windowAA,
    thread half &outY, thread half2 &outUV
) {
    if (windowAA) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        outY = (lumaTex.sample(previewSampler, uv0).r
              + lumaTex.sample(previewSampler, uv1).r
              + lumaTex.sample(previewSampler, uv2).r
              + lumaTex.sample(previewSampler, uv3).r) * half(0.25);
        outUV = (chromaTex.sample(previewSampler, uv0 + chromaOffset).rg
               + chromaTex.sample(previewSampler, uv1 + chromaOffset).rg
               + chromaTex.sample(previewSampler, uv2 + chromaOffset).rg
               + chromaTex.sample(previewSampler, uv3 + chromaOffset).rg) * half(0.25);
    } else {
        outY = lumaTex.sample(previewSampler, uv).r;
        outUV = chromaTex.sample(previewSampler, uv + chromaOffset).rg;
    }
}
static inline half previewNativeStaticLocalContrast(
    texture2d<half, access::sample> a,
    texture2d<half, access::sample> aChroma,
    texture2d<half, access::sample> b,
    texture2d<half, access::sample> bChroma,
    float2 uv,
    float2 stepPx,
    float4 clampRect,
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
    half2 cm0 = half2(half(0.5));
    half maxRGBSpan = half(0.0);
    if (chromaStaticAnchor) {
        half2 ca0 = aChroma.sample(previewSampler, uv + chromaOffsets.xy).rg;
        half2 cb0 = bChroma.sample(previewSampler, uv + chromaOffsets.zw).rg;
        half2 dC0 = abs(ca0 - cb0) * half(255.0 / 224.0);
        cm0 = half(0.5) * (ca0 + cb0);
        half2 cSat = abs(cm0 - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
        centerChromaStatic = max(dC0.x, dC0.y) < half(0.018) && max(cSat.x, cSat.y) >= half(0.045);
    }
    int staticCount = 0;
    for (int i = 0; i < 8; ++i) {
        float2 p = clamp(uv + dirs[i] * stepPx, clampRect.xy, clampRect.zw);
        half ya = a.sample(previewNearestSampler, p).r;
        half yb = b.sample(previewNearestSampler, p).r;
        if (abs(ya - yb) * half(255.0 / 219.0) < half(0.018)) {
            half ym = half(0.5) * (ya + yb);
            minY = min(minY, ym);
            maxY = max(maxY, ym);
            if (chromaStaticAnchor && centerChromaStatic) {
                half2 ca = aChroma.sample(previewSampler, p + chromaOffsets.xy).rg;
                half2 cb = bChroma.sample(previewSampler, p + chromaOffsets.zw).rg;
                half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                if (max(dcp.x, dcp.y) < half(0.018)) {
                    half2 dC = (half(0.5) * (ca + cb) - cm0) * half(255.0 / 224.0);
                    if (max(abs(dC.x), abs(dC.y)) >= half(0.035)) {
                        maxRGBSpan = max(
                            maxRGBSpan, bt2100RGBContrast((ym - centerY) * half(255.0 / 219.0), dC));
                    }
                }
            }
            staticCount += 1;
        }
    }
    if (staticCount < minStaticCount) return half(0.0);
    return max((maxY - minY) * half(255.0 / 219.0), maxRGBSpan);
}
kernel void previewSelectMotion(
    texture2d<half, access::sample> lowA [[texture(0)]],
    texture2d<half, access::sample> lowAChroma [[texture(1)]],
    texture2d<half, access::sample> lowB [[texture(2)]],
    texture2d<half, access::sample> lowBChroma [[texture(3)]],
    texture2d<half, access::sample> lowMid [[texture(4)]],
    texture2d<half, access::sample> motion [[texture(5)]],
    texture2d<half, access::write> detailOut [[texture(6)]],
    texture2d<half, access::sample> forwardMotion [[texture(7), function_constant(previewHasForwardMotion)]],
    texture2d<half, access::sample> fullA [[texture(8)]],
    texture2d<half, access::sample> fullB [[texture(9)]],
    texture2d<half, access::sample> lowMidChroma [[texture(10), function_constant(previewChromaticRescueActive)]],
    constant float4 &weights [[buffer(0)]],
    constant float4 &motionScale [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
#define PG_SELECT_HAS_FORWARD previewHasForwardMotion
#define PG_SELECT_SAMPLE_MID previewSampleMid
#define PG_SELECT_CHROMATIC_RESCUE previewChromaticRescueActive
#define PG_SELECT_HAS_ANCHOR_PARAM 0
#define PG_SELECT_USE_ANCHOR_MAP false
#define PG_SELECT_FLAGS uint(motionScale.w + 0.5f)
#define PG_SELECT_RESTORE_STATIC (weights.y > 0.5f)
#define PG_SELECT_COMPUTE_FASTPATH false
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
// Fused single-pass hybrid midpoint decode directly to 10-bit/8-bit preview drawable,
// eliminating the 12.4 MB 4K 420v intermediate round-trip and its 8-bit quantization loss.
// Neutralizes Apple VTLowLatencyFrameInterpolation's vertical clamp-to-zero border padding on non-16-aligned
// 420v heights (e.g. 1920x1080), where out-of-bounds vertical taps scale raw NV12 (Y, Cb, Cr) by s in (0, 1)
// and produce bright green Cb/Cr->0 strips and dark Y->0 smudges along the top/bottom border rows.
static inline half previewVTVerticalBorderGuard(
    texture2d<half, access::sample> lowATex,
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowBTex,
    texture2d<half, access::sample> lowBChroma,
    texture2d<half, access::sample> lowMidTex,
    float2 uv,
    float2 lowChromaOffset,
    half tHalf,
    thread half &midY,
    thread half2 &midUV
) {
    uint lowH = lowMidTex.get_height();
    if ((lowH & 15u) == 0u) return half(0.0);
    // Apple VT operates on the full physical lowMidTex buffer (VTFrameProcessorFrame carries no contentRect),
    // so vertical clamp-to-zero padding occurs strictly at physical uv.y in {0, 1}, matching HybridShaders.metal.
    float lowEdgePx = min(uv.y, 1.0f - uv.y) * float(lowH);
    if (lowEdgePx >= 16.0f) return half(0.0);

    float inDir = uv.y < 0.5f ? 1.0f : -1.0f;
    float cStepY = 2.0f / float(lowH);
    float2 uvIn = clamp(uv + float2(0.0f, inDir * 2.0f * cStepY), float2(0.0f), float2(1.0f));

    half2 cA0 = lowAChroma.sample(previewSampler, uv + lowChromaOffset).rg;
    half2 cB0 = lowBChroma.sample(previewSampler, uv + lowChromaOffset).rg;
    half2 cA1 = lowAChroma.sample(previewSampler, uvIn + lowChromaOffset).rg;
    half2 cB1 = lowBChroma.sample(previewSampler, uvIn + lowChromaOffset).rg;
    half2 cFloor = min(min(cA0, cB0), min(cA1, cB1));

    // Lockstep scaling toward (0, 0): both Cb and Cr drop below cFloor by the same factor s < 1.
    // Require >1.25 LSB absolute drop in both channels so 8-bit rounding noise never triggers,
    // while ramping to 1.0 by 2.8% drop so residual green excess stays <= 3/255 (~1 LSB).
    half2 dropAbs = max(half2(0.0), cFloor - midUV);
    half minDropAbs = min(dropAbs.x, dropAbs.y);
    half2 ratio = midUV / max(cFloor, half2(0.06));
    half minDropFrac = min(half(1.0) - ratio.x, half(1.0) - ratio.y);
    half ratioGap = abs(ratio.x - ratio.y);
    half lockstepGate = half(1.0) - smoothstep(half(0.20), half(0.38), ratioGap);
    half borderFade = half(1.0) - smoothstep(half(12.0), half(16.0), half(lowEdgePx));
    half dropGate = smoothstep(half(1.25 / 255.0), half(2.8 / 255.0), minDropAbs)
        * smoothstep(half(0.008), half(0.024), minDropFrac);
    half corruptW = dropGate * lockstepGate * borderFade;
    if (corruptW <= half(0.001)) return half(0.0);

    midUV = mix(midUV, mix(cA0, cB0, tHalf), corruptW);

    half yA0 = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
    half yB0 = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
    half yA1 = saturate(nv12Luma(lowATex.sample(previewSampler, uvIn).r));
    half yB1 = saturate(nv12Luma(lowBTex.sample(previewSampler, uvIn).r));
    half yFloor = min(min(yA0, yB0), min(yA1, yB1));
    if (midY < yFloor) {
        half yDropW = smoothstep(half(0.008), half(0.045), yFloor - midY) * corruptW;
        midY = mix(midY, mix(yA0, yB0, tHalf), yDropW);
    }
    return corruptW;
}
fragment float4 previewHybridFragment(
    PreviewVertex in [[stage_in]],
    texture2d<half, access::sample> aTex [[texture(0)]],
    texture2d<half, access::sample> aChroma [[texture(1)]],
    texture2d<half, access::sample> bTex [[texture(2)]],
    texture2d<half, access::sample> bChroma [[texture(3)]],
    texture2d<half, access::sample> lowATex [[texture(4)]],
    texture2d<half, access::sample> lowAChroma [[texture(5)]],
    texture2d<half, access::sample> lowBTex [[texture(6)]],
    texture2d<half, access::sample> lowBChroma [[texture(7)]],
    texture2d<half, access::sample> lowMidTex [[texture(8)]],
    texture2d<half, access::sample> lowMidChroma [[texture(9)]],
    texture2d<half, access::sample> motionDetail [[texture(10), function_constant(previewHasMotion)]],
    texture2d<half, access::sample> anchorMap [[texture(11), function_constant(previewHasAnchorMap)]],
    constant HybridPreviewUniforms &u [[buffer(0)]]
) {
    float2 px = in.position.xy;
    SourceUniforms src = u.primary;
    if (px.x < src.fitRect.x || px.x >= src.fitMax.x || px.y < src.fitRect.y || px.y >= src.fitMax.y) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    uint postFlags = uint(u.post.y + 0.5f);
    bool extSpec = previewUseSpec && previewUseExtSpec;
    bool hdr10Deband = previewUseSpec ? previewSpecHDR10Deband : ((postFlags & 2u) != 0u);
    bool rcasHDRTextGuard = extSpec ? previewSpecRCASHDRTextGuard : ((postFlags & 4u) != 0u);
    bool chromaJBU = previewUseSpec ? previewSpecChromaJBU : ((postFlags & 8u) != 0u);
    bool useTPDFDither = previewUseSpec ? previewSpecTPDFDither : ((postFlags & 32u) != 0u);
    bool smoothEnhancedHDR = previewUseSpec ? previewSpecSmoothEnhancedHDR : ((postFlags & 64u) != 0u);
    bool ditherActive = !previewUseSpec || previewSpecDitherEnabled;
    if ((!previewUseSpec || previewSpecCompare) && u.split.x > 0.5f && px.x < u.split.y) {
        float cmpColorMode = previewUseSpec ? float(previewSpecColorMode) : src.flags.y;
        if (useTPDFDither || smoothEnhancedHDR) {
            float3 origF;
            if ((!previewUseSpec || previewSpecHasRCAS) && u.post.x > 0.001f
                && chromaJBU && src.flags.x > 0.5f && src.fitMax.z <= 0.0f) {
                uint splitHDRMode = src.flags.x > 1.5f ? uint(src.flags.x - 0.5f) : 0u;
                origF = sampleNV12ChromaJBUWithLumaRCASF32(
                    aTex, aChroma, src, px, half(u.post.x), hdr10Deband, rcasHDRTextGuard, splitHDRMode,
                    smoothEnhancedHDR);
            } else {
                origF = sampleSourcePreFinalizeF32(aTex, aChroma, src, px, hdr10Deband, chromaJBU, smoothEnhancedHDR);
                if ((!previewUseSpec || previewSpecHasRCAS) && u.post.x > 0.001f) {
                    half3 n = half3(sampleSourcePreFinalizeF32(aTex, aChroma, src, px + float2(0.0f, -1.0f), false, chromaJBU, smoothEnhancedHDR));
                    half3 s = half3(sampleSourcePreFinalizeF32(aTex, aChroma, src, px + float2(0.0f, 1.0f), false, chromaJBU, smoothEnhancedHDR));
                    half3 e = half3(sampleSourcePreFinalizeF32(aTex, aChroma, src, px + float2(1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR));
                    half3 w = half3(sampleSourcePreFinalizeF32(aTex, aChroma, src, px + float2(-1.0f, 0.0f), false, chromaJBU, smoothEnhancedHDR));
                    origF = float3(previewApplyRCAS(
                        half3(origF), n, s, e, w, half(u.post.x), src.flags.x > 1.5f || src.flags.x < -0.5f, rcasHDRTextGuard));
                }
            }
            return finalizePreviewOutputF32(origF, cmpColorMode, px, u.split.z, ditherActive, useTPDFDither);
        }
        half3 orig;
        if ((!previewUseSpec || previewSpecHasRCAS) && u.post.x > 0.001f
            && chromaJBU && src.flags.x > 0.5f && src.fitMax.z <= 0.0f) {
            uint splitHDRMode = src.flags.x > 1.5f ? uint(src.flags.x - 0.5f) : 0u;
            orig = sampleNV12ChromaJBUWithLumaRCAS(
                aTex, aChroma, src, px, half(u.post.x), hdr10Deband, rcasHDRTextGuard, splitHDRMode);
        } else {
            orig = sampleSourcePreFinalize(aTex, aChroma, src, px, hdr10Deband, chromaJBU);
            if ((!previewUseSpec || previewSpecHasRCAS) && u.post.x > 0.001f) {
                half3 n = sampleSourcePreFinalize(aTex, aChroma, src, px + float2(0.0f, -1.0f), false, chromaJBU);
                half3 s = sampleSourcePreFinalize(aTex, aChroma, src, px + float2(0.0f, 1.0f), false, chromaJBU);
                half3 e = sampleSourcePreFinalize(aTex, aChroma, src, px + float2(1.0f, 0.0f), false, chromaJBU);
                half3 w = sampleSourcePreFinalize(aTex, aChroma, src, px + float2(-1.0f, 0.0f), false, chromaJBU);
                orig = previewApplyRCAS(
                    orig, n, s, e, w, half(u.post.x), src.flags.x > 1.5f || src.flags.x < -0.5f, rcasHDRTextGuard);
            }
        }
        orig = finalizePreviewColor(orig, cmpColorMode);
        if (ditherActive && u.split.z > 0.0f) {
            orig = saturate(orig + half3(triangularDither(px) * half(u.split.z)));
        }
        return float4(float3(orig), 1.0f);
    }
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    uint hdrMode = previewUseSpec ? previewSpecHDRMode : (src.flags.x > 1.5f ? uint(src.flags.x - 0.5f) : 0u);
    bool applyHDRTextGuard = (hdrMode >= 1u) && rcasHDRTextGuard;
    float colorMode = previewUseSpec ? float(previewSpecColorMode) : src.flags.y;
    uint qualityFlags = uint(u.weights.w + 0.5f);
    constexpr bool edgeRefine = true;
    constexpr bool hudDehalo = true;
    bool spatialMovingDetail = (previewUseSpec ? previewSpecSpatialMovingDetail : ((qualityFlags & 8u) != 0u)) && previewHasMotion;
    const bool iconEnvelope = !previewHasMotion;
    constexpr bool adaptiveCAS = true;
    bool identityLow = previewUseSpec ? previewSpecIdentityLow : ((qualityFlags & 64u) != 0u);
    constexpr bool motionOOBGuard = true;
    constexpr bool shaderGatherOpt = true;
    constexpr bool staticContourGuard = true;
    constexpr bool haloSuppress = true;
    constexpr bool bilateralFlowRescue = true;
    bool vtBorderGuard = previewUseSpec ? previewSpecVTBorderGuard : ((qualityFlags & 8192u) != 0u);
    bool exactPhaseActive = extSpec ? previewSpecExactPhase : ((qualityFlags & 131072u) != 0u);
    constexpr bool chromaStaticAnchor = true;
    half4 md = half4(0.0);
    bool lowStatic = false;
    bool hasPorterDuff = false;
    bool bilateralRescue = false;
    bool hudDisocc = false;
    if (previewHasMotion) {
        md = motionDetail.sample(previewNearestSampler, uv);
        hasPorterDuff = md.z >= half(3.5);
        if (hasPorterDuff) md.z -= half(4.0);
        lowStatic = md.z >= half(1.5);
        if (lowStatic) md.z -= half(2.0);
        bilateralRescue = md.w >= half(3.5);
        if (bilateralRescue) md.w -= half(4.0);
        hudDisocc = !bilateralRescue && md.w >= half(1.5);
        if (hudDisocc) md.w -= half(2.0);
    } else if (u.weights.y > 0.5f) {
        half3 la = lowBlur(lowATex, lowAChroma, uv, hdrMode);
        half3 lb = lowBlur(lowBTex, lowBChroma, uv, hdrMode);
        lowStatic = length(la - lb) < half(0.012);
    }
    float t = u.weights.x;
    half tHalf = half(t);
    float phaseDelta = exactPhaseActive ? (t - clamp(floor(t * 8.0f + 0.5f), 1.0f, 7.0f) * 0.125f) : 0.0f;
    float2 lowChromaOffset = identityLow ? 0.5f * (u.offsets.xy + u.offsets.zw) : float2(0.0f);
    half rcasStrength = (!previewUseSpec || previewSpecHasRCAS) ? half(u.post.x) : half(0.0);
    float2 pxUVStep = src.fitRect.zw * src.uvRect.zw;
    half pairedConfidence = spatialMovingDetail
        ? smoothstep(half(0.05), half(0.45), min(md.z, md.w)) : half(0.0);
    bool windowAA = previewUseSpec ? previewSpecWindowAA : (u.split.w > 0.5f && src.fitMax.z > 0.0f);
    float2 srcTexStep = 1.0f / float2(aTex.get_width(), aTex.get_height());
    bool preDebandActive = hdr10Deband && hdrMode >= 1u && !windowAA;
    float srcPixelsPerOutPixel = windowAA ? (float(aTex.get_width()) * src.fitMax.z * 4.0f) : 1.0f;
    half detailScale = windowAA ? half(1.0f - smoothstep(1.0f, 2.0f, srcPixelsPerOutPixel)) : half(1.0);
    half staticW = half(0.0);
    half yA = half(0.0), yB = half(0.0);
    half2 caUV = half2(0.0), cbUV = half2(0.0);
    if (lowStatic) {
        sampleStaticPlane(aTex, aChroma, uv, u.offsets.xy, src, windowAA, yA, caUV);
        sampleStaticPlane(bTex, bChroma, uv, u.offsets.zw, src, windowAA, yB, cbUV);
        half dY = (yA - yB) * half(255.0 / 219.0);
        half2 dCbCr = (caUV - cbUV) * half(255.0 / 224.0);
        half dR, dG, dB;
        if (hdrMode >= 1u) {
            dR = dY + half(1.4746) * dCbCr.y;
            dG = dY + fma(half(-0.57135), dCbCr.y, half(-0.16455) * dCbCr.x);
            dB = dY + half(1.8814) * dCbCr.x;
        } else {
            dR = dY + half(1.5748) * dCbCr.y;
            dG = dY + fma(half(-0.468124), dCbCr.y, half(-0.187324) * dCbCr.x);
            dB = dY + half(1.8556) * dCbCr.x;
        }
        staticW = reverseSmoothstep(half(0.022), half(0.011), sqrt(dR * dR + dG * dG + dB * dB));
        if (iconEnvelope && !(staticContourGuard && previewHasMotion) && staticW > half(0.001)) {
            staticW *= half(1.0) - iconEnvelopeRelease(
                lowATex, lowAChroma, lowBTex, lowBChroma, lowMidTex, lowMidChroma, uv);
        }
        bool hasLocalStaticMotion = !previewHasMotion
            || md.z >= half(0.001) || md.w >= half(0.001)
            || abs(md.x) >= half(1e-4) || abs(md.y) >= half(1e-4)
            || abs(dY) >= half(0.004);
        if (staticContourGuard && hasLocalStaticMotion && staticW > half(0.001)) {
            staticW *= nativeStaticNeighborGateNV12(aTex, bTex, uv, 2.0f * srcTexStep, src.clampRect);
        }
        if (staticW >= half(0.999) && pairedConfidence == half(0.0) && !bilateralRescue) {
            half debYA = yA;
            half debYB = yB;
            if (hdr10Deband && hdrMode >= 1u && !windowAA) {
                debYA = debandHDR10Luma(aTex, uv, px, src.clampRect, yA);
                debYB = debandHDR10Luma(bTex, uv, px, src.clampRect, yB);
            }
            half rawStaticY = mix(debYA, debYB, tHalf);
            half2 rawStaticUV = (chromaJBU && !windowAA)
                ? clamp(
                    sampleChromaJBU(aTex, aChroma, uv, u.offsets.xy, src.clampRect, yA, true, caUV) + (cbUV - caUV) * tHalf,
                    half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)))
                : mix(caUV, cbUV, tHalf);
            half yStatic = saturate(nv12Luma(rawStaticY));
            if ((!previewUseSpec || previewSpecHasRCAS) && rcasStrength > half(0.001)) {
                half yN = saturate(nv12Luma(mix(
                    aTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                    bTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                    tHalf)));
                half yS = saturate(nv12Luma(mix(
                    aTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                    bTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                    tHalf)));
                half yE = saturate(nv12Luma(mix(
                    aTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                    bTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                    tHalf)));
                half yW = saturate(nv12Luma(mix(
                    aTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                    bTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                    tHalf)));
                yStatic = previewApplyLumaRCAS(yStatic, yN, yS, yE, yW, rcasStrength, applyHDRTextGuard);
            }
            return finalizeNV12PreviewOutput(
                yStatic, rawStaticUV, hdrMode, colorMode, px, u.split.z, ditherActive,
                useTPDFDither, smoothEnhancedHDR);
        }
    }
    half midY;
    half4 cachedMidQuad = half4(0.0);
    float2 cachedMidCenter = float2(0.0f);
    float2 cachedMidFrac = float2(0.0f);
    float2 cachedMidInvSize = float2(0.0f);
    half midRawPreDeband = half(0.0);
    if (windowAA && srcPixelsPerOutPixel > 2.0f) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        half mLuma = (lowMidTex.sample(previewSampler, uv0).r
                    + lowMidTex.sample(previewSampler, uv1).r
                    + lowMidTex.sample(previewSampler, uv2).r
                    + lowMidTex.sample(previewSampler, uv3).r) * half(0.25);
        midY = saturate(nv12Luma(mLuma));
    } else {
        bool identityOutputMatch = shaderGatherOpt && identityLow
            && abs(pxUVStep.x * float(lowMidTex.get_width()) - 1.0f) < 1e-3f
            && abs(pxUVStep.y * float(lowMidTex.get_height()) - 1.0f) < 1e-3f;
        half midRaw = identityOutputMatch
            ? lowMidTex.sample(previewSampler, uv).r
            : half(hybridCatmullRomQuad(
                lowMidTex, uv, edgeRefine,
                cachedMidQuad, cachedMidCenter, cachedMidFrac, cachedMidInvSize));
        midRawPreDeband = midRaw;
        if (preDebandActive) {
            midRaw = debandHDR10LumaWithStep(lowMidTex, uv, px, src.clampRect, srcTexStep, midRaw, true);
        }
        midY = saturate(nv12Luma(midRaw));
    }
    half2 midUV = lowMidChroma.sample(previewSampler, uv + lowChromaOffset).rg;
    half vtBorderCorruptW = vtBorderGuard
        ? previewVTVerticalBorderGuard(
            lowATex, lowAChroma, lowBTex, lowBChroma, lowMidTex, uv, lowChromaOffset, tHalf, midY, midUV)
        : half(0.0);
    half y = midY;
    half alignedY = midY;
    half alignedWeight = half(0.0);
    half2 outChroma = (chromaJBU && identityLow && !windowAA)
        ? mix(sampleChromaJBU(lowMidTex, lowMidChroma, uv, lowChromaOffset, src.clampRect, midRawPreDeband, true, midUV),
              midUV, vtBorderCorruptW)
        : midUV;
    bool appliedMotion = false;
    bool hasBilateralMotion = false;
    half motionConf = half(0.0);
    float2 motionUV = uv;
    bool motionRefIsB = false;
    if (previewHasMotion && detailScale > half(0.01)) {
        bool isSameSelectAndLow = (extSpec && previewSpecSameMotionLowSize)
            ? true
            : (motionDetail.get_width() == lowMidTex.get_width()
                && motionDetail.get_height() == lowMidTex.get_height());
        if (edgeRefine && !exactPhaseActive && (!bilateralRescue || isSameSelectAndLow)
            && (!spatialMovingDetail || pairedConfidence == half(0.0))) {
            float2 mdCenter, mdFrac, p00, p10, p01, p11;
            half l00, l10, l01, l11;
            if (previewUseSpec && previewSpecSameMotionLowSize) {
                // Reuse the exact 2x2 gather quad already fetched by hybridCatmullRomQuad
                // (MSL 6.12.2 gather order: x=(0,1), y=(1,1), z=(1,0), w=(0,0)), saving 4 fetches/pixel.
                mdCenter = cachedMidCenter;
                mdFrac = cachedMidFrac;
                p00 = mdCenter * cachedMidInvSize;
                p10 = (mdCenter + float2(1.0f, 0.0f)) * cachedMidInvSize;
                p01 = (mdCenter + float2(0.0f, 1.0f)) * cachedMidInvSize;
                p11 = (mdCenter + float2(1.0f, 1.0f)) * cachedMidInvSize;
                l00 = saturate(nv12Luma(cachedMidQuad.w));
                l10 = saturate(nv12Luma(cachedMidQuad.z));
                l01 = saturate(nv12Luma(cachedMidQuad.x));
                l11 = saturate(nv12Luma(cachedMidQuad.y));
            } else {
                float2 mdSize = float2(motionDetail.get_width(), motionDetail.get_height());
                float2 mdPos = uv * mdSize;
                mdCenter = floor(mdPos - 0.5f) + 0.5f;
                mdFrac = mdPos - mdCenter;
                p00 = mdCenter / mdSize;
                p10 = (mdCenter + float2(1.0f, 0.0f)) / mdSize;
                p01 = (mdCenter + float2(0.0f, 1.0f)) / mdSize;
                p11 = (mdCenter + float2(1.0f, 1.0f)) / mdSize;
                l00 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p00).r));
                l10 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p10).r));
                l01 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p01).r));
                l11 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p11).r));
            }
            half lRange = max(max(l00, l10), max(l01, l11)) - min(min(l00, l10), min(l01, l11));
            if (lRange > half(0.02)) {
                float d00 = abs(float(midY - l00)) + 0.015f * length(mdFrac);
                float d10 = abs(float(midY - l10)) + 0.015f * length(mdFrac - float2(1.0f, 0.0f));
                float d01 = abs(float(midY - l01)) + 0.015f * length(mdFrac - float2(0.0f, 1.0f));
                float d11 = abs(float(midY - l11)) + 0.015f * length(mdFrac - float2(1.0f, 1.0f));
                float2 bestUV = p00;
                float bestD = d00;
                if (d10 < bestD) { bestD = d10; bestUV = p10; }
                if (d01 < bestD) { bestD = d01; bestUV = p01; }
                if (d11 < bestD) { bestUV = p11; }
                md = motionDetail.sample(previewNearestSampler, bestUV);
                if (md.z >= half(3.5)) md.z -= half(4.0);
                if (md.z >= half(1.5)) md.z -= half(2.0);
                bilateralRescue = md.w >= half(3.5);
                if (bilateralRescue) md.w -= half(4.0);
                hudDisocc = !bilateralRescue && md.w >= half(1.5);
                if (hudDisocc) md.w -= half(2.0);
            }
        }
        half wA = md.z;
        half wB = md.w;
        float2 bestDUV = float2(md.xy);
        float2 uvA = uv + t * bestDUV;
        float2 uvB = uv - (1.0f - t) * bestDUV;
        bool inBoundsA = true;
        bool inBoundsB = true;
        if (motionOOBGuard) {
            float2 uvMaxBound = src.uvRect.xy + src.uvRect.zw;
            inBoundsA = !(any(uvA < src.uvRect.xy) || any(uvA > uvMaxBound));
            inBoundsB = !(any(uvB < src.uvRect.xy) || any(uvB > uvMaxBound));
            if (!inBoundsA) wA = half(0.0);
            if (!inBoundsB) wB = half(0.0);
            uvA = clamp(uvA, src.clampRect.xy, src.clampRect.zw);
            uvB = clamp(uvB, src.clampRect.xy, src.clampRect.zw);
        }
        if (spatialMovingDetail) {
            pairedConfidence = smoothstep(half(0.05), half(0.45), min(wA, wB));
        }
        if (wA + wB > half(0.02)) {
            appliedMotion = true;
            hasBilateralMotion = min(wA, wB) >= half(0.35);
            half wa = half(1.0 - t) * wA;
            half wb = half(t) * wB;
            half invWAB = half(1.0) / max(wa + wb, half(1e-4));
            half conf = max(wA, wB) * detailScale;
            motionConf = conf;
            motionRefIsB = wb > wa;
            motionUV = motionRefIsB ? uvB : uvA;
            half srcAY = midY, srcBY = midY;
            half baseAY = midY, baseBY = midY;
            half hiAY = half(0.0), hiBY = half(0.0);
            half2 srcAUV = midUV, srcBUV = midUV;
            half2 hiAUV = half2(0.0), hiBUV = half2(0.0);
            half jbuAY = half(0.0), jbuBY = half(0.0);
            half aligned4KW = half(0.0);
            bool singleSidedHUD = staticContourGuard && hudDehalo
                && ((wB > half(0.70) && wA < half(0.05)) || (wA > half(0.70) && wB < half(0.05)));
            bool identityFix = identityLow && ((qualityFlags & 1048576u) != 0u);
            bool identityExact = identityFix
                && (exactPhaseActive && !hudDisocc && min(wA, wB) > half(0.15));
            bool skipIdentityChroma = shaderGatherOpt && identityLow && !singleSidedHUD && !identityExact;
            bool needsA = !(shaderGatherOpt && identityLow)
                || (hudDehalo && wA > half(0.70) && wB < half(0.05))
                || pairedConfidence > half(0.0)
                || identityExact;
            bool needsB = !(shaderGatherOpt && identityLow)
                || (hudDehalo && wB > half(0.70) && wA < half(0.05))
                || pairedConfidence > half(0.0)
                || identityExact;
            if (wA > half(0.01) && needsA) {
                half rawAY = aTex.sample(previewSampler, uvA).r;
                jbuAY = rawAY;
                if (identityLow) {
                    if (preDebandActive) {
                        rawAY = debandHDR10LumaWithStep(aTex, uvA, px, src.clampRect, srcTexStep, rawAY, false);
                    }
                    srcAY = saturate(nv12Luma(rawAY));
                    baseAY = srcAY;
                    if (!skipIdentityChroma) {
                        srcAUV = aChroma.sample(previewSampler, uvA + u.offsets.xy).rg;
                    }
                } else {
                    half rawBaseAY = lowATex.sample(previewSampler, uvA).r;
                    if (preDebandActive) {
                        rawAY = debandHDR10LumaWithStep(aTex, uvA, px, src.clampRect, srcTexStep, rawAY, false);
                        rawBaseAY = debandHDR10LumaWithStep(lowATex, uvA, px, src.clampRect, srcTexStep, rawBaseAY, true);
                    }
                    srcAY = saturate(nv12Luma(rawAY));
                    baseAY = saturate(nv12Luma(rawBaseAY));
                    hiAY = srcAY - baseAY;
                    srcAUV = aChroma.sample(previewSampler, uvA + u.offsets.xy).rg;
                    hiAUV = srcAUV - lowAChroma.sample(previewSampler, uvA).rg;
                }
            }
            if (wB > half(0.01) && needsB) {
                half rawBY = bTex.sample(previewSampler, uvB).r;
                jbuBY = rawBY;
                if (identityLow) {
                    if (preDebandActive) {
                        rawBY = debandHDR10LumaWithStep(bTex, uvB, px, src.clampRect, srcTexStep, rawBY, false);
                    }
                    srcBY = saturate(nv12Luma(rawBY));
                    baseBY = srcBY;
                    if (!skipIdentityChroma) {
                        srcBUV = bChroma.sample(previewSampler, uvB + u.offsets.zw).rg;
                    }
                } else {
                    half rawBaseBY = lowBTex.sample(previewSampler, uvB).r;
                    if (preDebandActive) {
                        rawBY = debandHDR10LumaWithStep(bTex, uvB, px, src.clampRect, srcTexStep, rawBY, false);
                        rawBaseBY = debandHDR10LumaWithStep(lowBTex, uvB, px, src.clampRect, srcTexStep, rawBaseBY, true);
                    }
                    srcBY = saturate(nv12Luma(rawBY));
                    baseBY = saturate(nv12Luma(rawBaseBY));
                    hiBY = srcBY - baseBY;
                    srcBUV = bChroma.sample(previewSampler, uvB + u.offsets.zw).rg;
                    hiBUV = srcBUV - lowBChroma.sample(previewSampler, uvB).rg;
                }
            }
            half baseY = midY;
            half2 baseUV = outChroma;
            half phaseMidY = midY;
            half2 phaseMidUV = outChroma;
            if (exactPhaseActive && !hudDisocc) {
                float2 uvMid = uv + phaseDelta * bestDUV;
                float2 uvMaxBound = src.uvRect.xy + src.uvRect.zw;
                bool inBoundsMid = !motionOOBGuard || !(any(uvMid < src.uvRect.xy) || any(uvMid > uvMaxBound));
                if (inBoundsMid) {
                    float2 uvMidC = clamp(uvMid, src.clampRect.xy, src.clampRect.zw);
                    half wShift = smoothstep(half(0.08), half(0.45), max(wA, wB)) * detailScale;
                    half rawSMidY = lowMidTex.sample(previewSampler, uvMidC).r;
                    half sMidY = saturate(nv12Luma(rawSMidY));
                    half2 sMidUV = lowMidChroma.sample(previewSampler, uvMidC + lowChromaOffset).rg;
                    phaseMidY = mix(midY, sMidY, wShift);
                    phaseMidUV = mix(outChroma, sMidUV, wShift);
                    baseY = phaseMidY;
                    baseUV = phaseMidUV;
                    if (chromaJBU && identityLow && !windowAA && wShift > half(0.5)) {
                        half2 jbuMid = sampleChromaJBU(lowMidTex, lowMidChroma, uvMidC, lowChromaOffset, src.clampRect, rawSMidY, true, sMidUV);
                        baseUV = mix(outChroma, jbuMid, wShift);
                    }
                }
            }
            bool rejectUncontaminatedDisocc = false;
            bool hudDehaloV2 = extSpec ? !previewSpecPreVTApplied : ((qualityFlags & 65536u) == 0u);
            bool verifiedHUDDisocc = false;
            if (hudDehalo) {
                if (wB > half(0.70) && wA < half(0.05)) {
                    half pull = wB * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseBY))) * half(0.45);
                    if (staticContourGuard && inBoundsA) {
                        half occA = abs(lowATex.sample(previewSampler, uvA).r - lowBTex.sample(previewSampler, uvA).r)
                            * half(255.0 / 219.0);
                        if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                            half curAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
                            half curBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
                            half2 curAUV = lowAChroma.sample(previewSampler, uv + (identityFix ? u.offsets.xy : float2(0.0f))).rg;
                            half2 curBUV = lowBChroma.sample(previewSampler, uv + (identityFix ? u.offsets.zw : float2(0.0f))).rg;
                            half2 baseBUV = lowBChroma.sample(
                                previewSampler, uvB + (identityLow ? u.offsets.zw : float2(0.0f))).rg;
                            half hudY = saturate(nv12Luma(lowATex.sample(previewSampler, uvA).r));
                            half2 hudUV = lowAChroma.sample(previewSampler, uvA + (identityFix ? u.offsets.xy : float2(0.0f))).rg;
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
                            if (hudDehaloV2 && hudDisocc && (escCheck < half(0.028) || toward < half(0.025))) {
                                // Porter-Duff (SIGGRAPH 1984) convex-combination HUD-bleed invariant:
                                // Black-outlined bright HUD digits (e.g. "$7,622") can contaminate midY only if
                                // (1) |escVec.x| explains >= 35% of |midY - baseBY| in the same sign (rejecting
                                // wrong-layer background samples like sky overwriting a dark moving palm tree),
                                // (2) the +/-4px 4K neighbor nuv is itself verified static, and
                                // (3) nY lies strictly beyond midY on the escape side.
                                half dMidBase = midY - baseBY;
                                if (abs(escVec.x) >= max(half(0.028), abs(dMidBase) * half(0.35))
                                    && (escVec.x * dMidBase) > half(0.0)) {
                                    float2 nStep = 4.0f / float2(aTex.get_width(), aTex.get_height());
                                    const float2 nOffs[4] = {
                                        float2(nStep.x, 0.0f), float2(-nStep.x, 0.0f),
                                        float2(0.0f, nStep.y), float2(0.0f, -nStep.y)
                                    };
                                    for (int k = 0; k < 4; ++k) {
                                        float2 nuv = clamp(uvA + nOffs[k], src.clampRect.xy, src.clampRect.zw);
                                        half nYA = saturate(nv12Luma(lowATex.sample(previewSampler, nuv).r));
                                        half nYB = saturate(nv12Luma(lowBTex.sample(previewSampler, nuv).r));
                                        if (abs(nYA - nYB) >= half(0.016)) continue;
                                        half nY = half(0.5) * (nYA + nYB);
                                        bool beyondMid = escVec.x > half(0.0)
                                            ? (nY > midY + half(0.08))
                                            : (nY < midY - half(0.08));
                                        if (!beyondMid) continue;
                                        half3 nHud = half3(nY, hudUV * half(255.0 / 224.0)) - baseC3;
                                        half nLen = length(nHud);
                                        if (nLen > half(0.04)) {
                                            toward = max(toward, dot(vMid, nHud) / nLen);
                                            escCheck = max(escCheck, dot(escVec, nHud) / nLen);
                                        }
                                    }
                                }
                            }
                            if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                pull = max(pull, wB);
                                verifiedHUDDisocc = true;
                                if (!skipIdentityChroma) {
                                    half2 refC = identityLow ? srcBUV : baseBUV;
                                    if (chromaJBU && identityLow && !windowAA) {
                                        refC = sampleChromaJBU(bTex, bChroma, uvB, u.offsets.zw, src.clampRect, jbuBY, true, srcBUV);
                                    }
                                    baseUV = mix(outChroma, refC, wB);
                                }
                            } else if (hudDisocc
                                && max(abs(midY - baseBY), max(abs(midUV.x - baseBUV.x), abs(midUV.y - baseBUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                rejectUncontaminatedDisocc = true;
                                pull = half(0.0);
                            }
                        }
                    }
                    baseY = mix(midY, baseBY, pull);
                } else if (wA > half(0.70) && wB < half(0.05)) {
                    half pull = wA * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseAY))) * half(0.45);
                    if (staticContourGuard && inBoundsB) {
                        half occB = abs(lowATex.sample(previewSampler, uvB).r - lowBTex.sample(previewSampler, uvB).r)
                            * half(255.0 / 219.0);
                        if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                            half curAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
                            half curBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
                            half2 curAUV = lowAChroma.sample(previewSampler, uv + (identityFix ? u.offsets.xy : float2(0.0f))).rg;
                            half2 curBUV = lowBChroma.sample(previewSampler, uv + (identityFix ? u.offsets.zw : float2(0.0f))).rg;
                            half2 baseAUV = lowAChroma.sample(
                                previewSampler, uvA + (identityLow ? u.offsets.xy : float2(0.0f))).rg;
                            half hudY = saturate(nv12Luma(lowBTex.sample(previewSampler, uvB).r));
                            half2 hudUV = lowBChroma.sample(previewSampler, uvB + (identityFix ? u.offsets.zw : float2(0.0f))).rg;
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
                            if (hudDehaloV2 && hudDisocc && (escCheck < half(0.028) || toward < half(0.025))) {
                                half dMidBase = midY - baseAY;
                                if (abs(escVec.x) >= max(half(0.028), abs(dMidBase) * half(0.35))
                                    && (escVec.x * dMidBase) > half(0.0)) {
                                    float2 nStep = 4.0f / float2(aTex.get_width(), aTex.get_height());
                                    const float2 nOffs[4] = {
                                        float2(nStep.x, 0.0f), float2(-nStep.x, 0.0f),
                                        float2(0.0f, nStep.y), float2(0.0f, -nStep.y)
                                    };
                                    for (int k = 0; k < 4; ++k) {
                                        float2 nuv = clamp(uvB + nOffs[k], src.clampRect.xy, src.clampRect.zw);
                                        half nYA = saturate(nv12Luma(lowATex.sample(previewSampler, nuv).r));
                                        half nYB = saturate(nv12Luma(lowBTex.sample(previewSampler, nuv).r));
                                        if (abs(nYA - nYB) >= half(0.016)) continue;
                                        half nY = half(0.5) * (nYA + nYB);
                                        bool beyondMid = escVec.x > half(0.0)
                                            ? (nY > midY + half(0.08))
                                            : (nY < midY - half(0.08));
                                        if (!beyondMid) continue;
                                        half3 nHud = half3(nY, hudUV * half(255.0 / 224.0)) - baseC3;
                                        half nLen = length(nHud);
                                        if (nLen > half(0.04)) {
                                            toward = max(toward, dot(vMid, nHud) / nLen);
                                            escCheck = max(escCheck, dot(escVec, nHud) / nLen);
                                        }
                                    }
                                }
                            }
                            if (escCheck >= half(0.028) && toward >= half(0.025)) {
                                pull = max(pull, wA);
                                verifiedHUDDisocc = true;
                                if (!skipIdentityChroma) {
                                    half2 refC = identityLow ? srcAUV : baseAUV;
                                    if (chromaJBU && identityLow && !windowAA) {
                                        refC = sampleChromaJBU(aTex, aChroma, uvA, u.offsets.xy, src.clampRect, jbuAY, true, srcAUV);
                                    }
                                    baseUV = mix(outChroma, refC, wA);
                                }
                            } else if (hudDisocc
                                && max(abs(midY - baseAY), max(abs(midUV.x - baseAUV.x), abs(midUV.y - baseAUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                                rejectUncontaminatedDisocc = true;
                                pull = half(0.0);
                            }
                        }
                    }
                    baseY = mix(midY, baseAY, pull);
                }
            }
            half singleSideBilateral = (haloSuppress && !verifiedHUDDisocc)
                ? smoothstep(half(0.05), half(0.25), min(wA, wB))
                : half(1.0);
            if ((needsA || needsB) && !rejectUncontaminatedDisocc) {
                half detailY = (hiAY * wa + hiBY * wb) * invWAB;
                half lumaDetailGain = half(1.0);
                if (singleSideBilateral < half(0.999)) {
                    half singleBaseY = wb > wa ? baseBY : baseAY;
                    half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), abs(midY - singleBaseY));
                    lumaDetailGain = mix(singleAgree, half(1.0), singleSideBilateral);
                }
                half envMinY = min(phaseMidY, min(wA > half(0.1) ? srcAY : phaseMidY, wB > half(0.1) ? srcBY : phaseMidY));
                half envMaxY = max(phaseMidY, max(wA > half(0.1) ? srcAY : phaseMidY, wB > half(0.1) ? srcBY : phaseMidY));
                y = clamp(baseY + conf * lumaDetailGain * detailY, envMinY, envMaxY);
            }
            if (pairedConfidence > half(0.0)) {
                half agrees = half(1.0) - smoothstep(half(0.012), half(0.045), abs(srcAY - srcBY));
                alignedWeight = pairedConfidence * agrees * detailScale;
                alignedY = mix(srcAY, srcBY, tHalf);
                if (staticW > half(0.0)) {
                    half originalY = saturate(nv12Luma(mix(yA, yB, tHalf)));
                    half movement = clamp(sign(alignedY - originalY) * (midY - originalY), half(0.0), half(1.0));
                    staticW *= half(1.0) - alignedWeight * smoothstep(half(0.025), half(0.10), movement);
                }
            }
            if (staticContourGuard && staticW > half(0.001) && min(wA, wB) > half(0.35)) {
                half originalY = saturate(nv12Luma(mix(yA, yB, tHalf)));
                half movY = mix(srcAY, srcBY, tHalf);
                half movSup = smoothstep(half(0.35), half(0.75), min(wA, wB))
                    * smoothstep(half(0.020), half(0.060), abs(movY - originalY));
                staticW *= half(1.0) - movSup;
            }
            if (!skipIdentityChroma && !rejectUncontaminatedDisocc) {
                half2 detailUV = (hiAUV * wa + hiBUV * wb) * invWAB;
                half2 uvMin = min(phaseMidUV, min(wA > half(0.1) ? srcAUV : phaseMidUV, wB > half(0.1) ? srcBUV : phaseMidUV));
                half2 uvMax = max(phaseMidUV, max(wA > half(0.1) ? srcAUV : phaseMidUV, wB > half(0.1) ? srcBUV : phaseMidUV));
                outChroma = clamp(baseUV + conf * singleSideBilateral * detailUV, uvMin, uvMax);
                aligned4KW = identityFix ? half(0.0) : (conf * singleSideBilateral);
            }
            if (exactPhaseActive && !hudDisocc && !rejectUncontaminatedDisocc
                && min(wA, wB) > half(0.15) && inBoundsA && inBoundsB) {
                half dY4k = abs(srcAY - srcBY);
                half2 dC4k = abs(srcAUV - srcBUV) * half(255.0 / 224.0);
                half err4k = max(dY4k, max(dC4k.x, dC4k.y));
                half exactBiW = smoothstep(half(0.20), half(0.75), min(wA, wB))
                    * reverseSmoothstep(half(0.055), half(0.016), err4k) * detailScale;
                y = mix(y, mix(srcAY, srcBY, tHalf), exactBiW);
                if (!skipIdentityChroma) {
                    outChroma = mix(outChroma, mix(srcAUV, srcBUV, tHalf), exactBiW);
                    aligned4KW = mix(aligned4KW, half(1.0), exactBiW);
                }
                motionConf = max(motionConf, exactBiW);
            }
            if (!identityFix && bilateralFlowRescue && bilateralRescue && !rejectUncontaminatedDisocc
                && wA > half(0.02) && wB > half(0.02)) {
                half dY4k = abs(srcAY - srcBY);
                half2 dC4k = abs(srcAUV - srcBUV) * half(255.0 / 224.0);
                half err4k = max(dY4k, max(dC4k.x, dC4k.y));
                half agreeHi = isSameSelectAndLow ? half(0.048) : half(0.085);
                half agreeLo = isSameSelectAndLow ? half(0.016) : half(0.030);
                half agree4k = reverseSmoothstep(agreeHi, agreeLo, err4k);
                half biW = min(wA, wB) * agree4k * detailScale;
                y = mix(y, mix(srcAY, srcBY, tHalf), biW);
                outChroma = mix(outChroma, mix(srcAUV, srcBUV, tHalf), biW);
                aligned4KW = mix(aligned4KW, half(1.0), biW);
                motionConf = max(motionConf, biW);
            }
            if (chromaJBU && !windowAA && (!identityLow || identityFix) && aligned4KW >= half(0.35)) {
                // Phase-coherent reference selection avoids SIMD32 divergence at t=0.5.
                bool preferB = t > 0.5f;
                bool useB = preferB
                    ? ((wB >= half(0.35) || wA <= half(0.01)) && wB > half(0.01) && needsB)
                    : (wA < half(0.35) && wB > half(0.01) && needsB);
                if (useB) {
                    half2 jbuC = sampleChromaJBU(bTex, bChroma, uvB, u.offsets.zw, src.clampRect, jbuBY, true, srcBUV);
                    outChroma = clamp(
                        outChroma + (jbuC - srcBUV) * aligned4KW,
                        half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)));
                } else if (wA > half(0.01) && needsA) {
                    half2 jbuC = sampleChromaJBU(aTex, aChroma, uvA, u.offsets.xy, src.clampRect, jbuAY, true, srcAUV);
                    outChroma = clamp(
                        outChroma + (jbuC - srcAUV) * aligned4KW,
                        half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)));
                }
            }
        }
    }
    bool preVTApplied = extSpec ? previewSpecPreVTApplied : ((qualityFlags & 65536u) != 0u);
    bool baseAllowStroke = !appliedMotion
        || (staticContourGuard && (!hasBilateralMotion || bilateralRescue));
    bool allowStrokeRecover = baseAllowStroke || (preVTApplied && previewHasAnchorMap);
    if (hudDehalo && !lowStatic && allowStrokeRecover && u.weights.y > 0.5f) {
        half syA = aTex.sample(previewSampler, uv).r;
        half syB = bTex.sample(previewSampler, uv).r;
        half dSY = abs(syA - syB) * half(255.0 / 219.0);
        if (dSY < half(0.012)) {
            uint aBits = previewHasAnchorMap
                ? uint(fma(float(anchorMap.sample(previewNearestSampler, uv).r), 255.0f, 0.5f))
                : 0u;
            bool persistentHUD = preVTApplied && ((aBits & 8u) != 0u);
            if (baseAllowStroke || persistentHUD) {
                half nbrGate = staticContourGuard
                    ? nativeStaticNeighborGateNV12(aTex, bTex, uv, 2.0f * srcTexStep, src.clampRect)
                    : half(1.0);
                half localStaticSpan = (staticContourGuard && nbrGate > half(0.1))
                    ? previewNativeStaticLocalContrast(
                        aTex, aChroma, bTex, bChroma, uv, srcTexStep, src.clampRect, u.offsets,
                        half(0.5) * (syA + syB), chromaStaticAnchor, haloSuppress ? 4 : 2)
                    : half(0.0);
                bool strongLocalEdge = staticContourGuard && localStaticSpan >= half(0.10);
                bool anchorHit = false;
                if (staticContourGuard && nbrGate > half(0.1) && !strongLocalEdge && (!appliedMotion || persistentHUD)) {
                    anchorHit = previewHasAnchorMap
                        ? ((aBits & 1u) != 0u)
                        : hasStaticContrastAnchor(
                            lowATex, lowAChroma, lowBTex, lowBChroma,
                            (floor(uv * float2(lowATex.get_width(), lowATex.get_height())) + 0.5f)
                                / float2(lowATex.get_width(), lowATex.get_height()),
                            1.0f / float2(lowATex.get_width(), lowATex.get_height()), chromaStaticAnchor);
                }
                bool contrastOK = !staticContourGuard || (nbrGate > half(0.1) && (strongLocalEdge || anchorHit));
                if (contrastOK) {
                    half lowAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
                    half lowBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
                    half midDev = max(half(0.0), max(min(lowAY, lowBY) - midY, midY - max(lowAY, lowBY)));
                    bool fastScaleAnchor = persistentHUD && anchorHit;
                    half midGate = (strongLocalEdge || fastScaleAnchor)
                        ? half(1.0)
                        : (half(1.0) - smoothstep(half(0.025), half(0.065), midDev));
                    half stYA = half(0.0), stYB = half(0.0);
                    half2 stCA = half2(0.0), stCB = half2(0.0);
                    sampleStaticPlane(aTex, aChroma, uv, u.offsets.xy, src, windowAA, stYA, stCA);
                    sampleStaticPlane(bTex, bChroma, uv, u.offsets.zw, src, windowAA, stYB, stCB);
                    half dSC = length((stCA - stCB) * half(255.0 / 224.0));
                    half strokeW = (half(1.0) - smoothstep(half(0.005), half(0.012), dSY))
                        * (half(1.0) - smoothstep(half(0.012), half(0.024), dSC))
                        * midGate
                        * nbrGate;
                    if (strokeW > half(0.01)) {
                        yA = stYA;
                        yB = stYB;
                        caUV = stCA;
                        cbUV = stCB;
                        staticW = max(staticW, strokeW);
                    }
                }
            }
        }
    }
    half pdStaticW = half(0.0);
    half pdStaticY = half(0.0);
    half2 pdStaticC = half2(half(0.5));
    half pdTrackW = half(0.0);
    if (preVTApplied && previewHasAnchorMap && hasPorterDuff && staticW < half(0.98) && u.weights.y > 0.5f) {
        half4 pdTex = anchorMap.sample(previewNearestSampler, uv);
        uint pdBits = uint(fma(float(pdTex.r), 255.0f, 0.5f));
        if ((pdBits & 16u) != 0u) {
            // Unified 4K-sharp Porter-Duff reconstruction (Porter & Duff, SIGGRAPH 1984):
            // I_M = m * B_M + (I_avg^4K - m * B_avg) = B_M + (I_avg^4K - B_avg) + (m - 1) * (B_M - B_avg).
            // Read bgClean directly from the nearest valid PD texel (already bilinearly sampled from smooth
            // cleanA/cleanB at 1056p), eliminating 0.0-luma bleed from adjacent opaque (bits & 8u) texels
            // and saving a second 4K anchorMap sample. Translucent track applies before alignedWeight (which
            // is damped by 1 - pdTrackW so unobstructed outside-ring sky cannot punch holes in the track),
            // while native-4K static thin borders (static4KW -> 1) lock after alignedWeight via pdStaticW.
            half m = half((pdBits >> 5) & 7u) * half(1.0 / 7.0);
            half bgAvgY = saturate(nv12Luma(pdTex.g));
            half2 bgAvgC = pdTex.ba;
            half rawAY4 = aTex.sample(previewSampler, uv).r;
            half rawBY4 = bTex.sample(previewSampler, uv).r;
            half fAY4 = saturate(nv12Luma(rawAY4));
            half fBY4 = saturate(nv12Luma(rawBY4));
            half2 fAC4Bilin = aChroma.sample(previewSampler, uv + u.offsets.xy).rg;
            half2 fBC4Bilin = bChroma.sample(previewSampler, uv + u.offsets.zw).rg;
            half iAvgY = half(0.5) * (fAY4 + fBY4);
            half2 iAvgCBilin = half(0.5) * (fAC4Bilin + fBC4Bilin);
            half dY4 = iAvgY - bgAvgY;
            half2 dC4Bilin = iAvgCBilin - bgAvgC;
            half d4K = abs(fAY4 - fBY4);
            half static4KW = (half(1.0) - smoothstep(half(0.008), half(0.018), d4K))
                * (half(1.0) - smoothstep(half(0.012), half(0.024),
                                          max(abs(fAC4Bilin.x - fBC4Bilin.x), abs(fAC4Bilin.y - fBC4Bilin.y)) * half(255.0 / 224.0)));
            half effM = mix(m, half(0.0), static4KW);
            half yGate = smoothstep(half(0.008), half(0.020), abs(dY4));
            half cGate = smoothstep(half(0.008), half(0.020), max(abs(dC4Bilin.x), abs(dC4Bilin.y)) * half(255.0 / 224.0));
            half rGate = max(max(yGate, cGate), static4KW) * (half(1.0) - staticW);
            if (chromaJBU && !windowAA && (rGate > half(0.001) || static4KW > half(0.5))) {
                half2 jbuA4 = sampleChromaJBU(aTex, aChroma, uv, u.offsets.xy, src.clampRect, rawAY4, true, fAC4Bilin);
                iAvgCBilin = clamp(
                    iAvgCBilin + (jbuA4 - fAC4Bilin),
                    half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)));
            }
            if (rGate > half(0.001)) {
                half2 dC4Out = iAvgCBilin - bgAvgC;
                half pdY = saturate(y + dY4 + (effM - half(1.0)) * (y - bgAvgY));
                half2 pdC = clamp(
                    outChroma + dC4Out + (effM - half(1.0)) * (outChroma - bgAvgC),
                    half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)));
                y = mix(y, pdY, rGate);
                outChroma = mix(outChroma, pdC, rGate);
                pdTrackW = rGate;
            }
            if (static4KW > half(0.5)) {
                pdStaticW = smoothstep(half(0.5), half(0.95), static4KW);
                pdStaticY = iAvgY;
                pdStaticC = iAvgCBilin;
            }
        } else if ((pdBits & 32u) != 0u) {
            // Safe native-4K thin-border fallback inside dilatedMask when coarse Pull-Push background
            // bleed rejects 1056p Porter-Duff sign consistency: early-out on moving luma so non-static
            // pixels skip chroma fetches and stay untouched.
            half rawAY4 = aTex.sample(previewSampler, uv).r;
            half rawBY4 = bTex.sample(previewSampler, uv).r;
            half fAY4 = saturate(nv12Luma(rawAY4));
            half fBY4 = saturate(nv12Luma(rawBY4));
            half d4K = abs(fAY4 - fBY4);
            if (d4K < half(0.018)) {
                half2 fAC4Bilin = aChroma.sample(previewSampler, uv + u.offsets.xy).rg;
                half2 fBC4Bilin = bChroma.sample(previewSampler, uv + u.offsets.zw).rg;
                half dC4K = max(abs(fAC4Bilin.x - fBC4Bilin.x), abs(fAC4Bilin.y - fBC4Bilin.y)) * half(255.0 / 224.0);
                half static4KW = (half(1.0) - smoothstep(half(0.008), half(0.018), d4K))
                    * (half(1.0) - smoothstep(half(0.012), half(0.024), dC4K));
                if (static4KW > half(0.5)) {
                    pdStaticW = smoothstep(half(0.5), half(0.95), static4KW);
                    pdStaticY = half(0.5) * (fAY4 + fBY4);
                    half2 avgC = half(0.5) * (fAC4Bilin + fBC4Bilin);
                    if (chromaJBU && !windowAA) {
                        half2 jbuA4 = sampleChromaJBU(aTex, aChroma, uv, u.offsets.xy, src.clampRect, rawAY4, true, fAC4Bilin);
                        avgC = clamp(avgC + (jbuA4 - fAC4Bilin), half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)));
                    }
                    pdStaticC = avgC;
                }
            }
        }
    }
    half haloSuppressW = half(0.0);
    // When Pre-VT inpainting already removed persistent HUD before VT, midY is HUD-free so
    // Karis/Salvi temporal-spatial box clamping must stand down to avoid clamping true moving walls.
    bool hudDehaloV2Post = !preVTApplied;
    if (haloSuppress && previewHasMotion && !lowStatic && motionConf < half(0.35)) {
        half lowAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
        half lowBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
        half frameDiff = abs(lowAY - lowBY);
        half midEscape = max(half(0.0), max(min(lowAY, lowBY) - midY, midY - max(lowAY, lowBY)));
        half lowConf = half(1.0) - smoothstep(half(0.05), half(0.35), motionConf);
        haloSuppressW = lowConf
            * smoothstep(half(0.045), half(0.14), frameDiff)
            * smoothstep(half(0.025), half(0.075), midEscape);
    }
    // Static-HUD non-static temporal-spatial color-box dehalo (Karis SIGGRAPH 2014 / Salvi GDC 2016):
    // Strict !lowStatic && staticW < 0.5 guard keeps static minimap icons/HUD strokes 100% untouched.
    // Neutral early-out (`outSat >= 0.025`) skips chroma escape probes on >90% of achromatic 4K pixels.
    if (hudDehaloV2Post && previewHasMotion && !lowStatic && staticW < half(0.5) && !hasBilateralMotion) {
        bool identityFixPost = identityLow && ((qualityFlags & 1048576u) != 0u);
        half fAY = saturate(nv12Luma(aTex.sample(previewSampler, uv).r));
        half fBY = saturate(nv12Luma(bTex.sample(previewSampler, uv).r));
        half yEsc = max(half(0.0), max(min(fAY, fBY) - y, y - max(fAY, fBY)));
        half2 fAUV = half2(half(0.5));
        half2 fBUV = half2(half(0.5));
        half2 cEscVec = half2(half(0.0));
        half cEscScaled = half(0.0);
        if (chromaStaticAnchor) {
            half2 outSat = abs(outChroma - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
            if (max(outSat.x, outSat.y) >= half(0.025)) {
                fAUV = lowAChroma.sample(previewSampler, uv + (identityFixPost ? u.offsets.xy : float2(0.0f))).rg;
                fBUV = lowBChroma.sample(previewSampler, uv + (identityFixPost ? u.offsets.zw : float2(0.0f))).rg;
                half2 minC0 = min(fAUV, fBUV);
                half2 maxC0 = max(fAUV, fBUV);
                cEscVec = (outChroma - clamp(outChroma, minC0, maxC0)) * half(255.0 / 224.0);
                cEscScaled = max(abs(cEscVec.x) * half(1.8814), abs(cEscVec.y) * half(1.4746));
            }
        }
        bool hasLumaEsc = yEsc >= half(0.020);
        bool hasChromaEsc = chromaStaticAnchor && cEscScaled >= half(0.034);
        if (hasLumaEsc || hasChromaEsc) {
            half bgMinY = min(fAY, fBY);
            half bgMaxY = max(fAY, fBY);
            half2 bgMinC = min(fAUV, fBUV);
            half2 bgMaxC = max(fAUV, fBUV);
            bool escHigh = hasLumaEsc && (y > bgMaxY);
            bool escLow = hasLumaEsc && (y < bgMinY);
            float2 lStep = 1.0f / float2(lowATex.get_width(), lowATex.get_height());
            // 1) Check L2-resident low-res static HUD anchor on escape side FIRST so 99% of moving
            // background pixels never pay 4K off-center aTex/bTex fetches. Inner ring (4..9 low-res px)
            // catches luma text halos; symmetric outer ring (16..28 low-res px, chroma-escape only)
            // catches fast-pan VT-warped chromatic HUD ghosts (e.g. shifted red/blue/purple UI copies).
            const float2 hudRing[28] = {
                float2(4.0f, 0.0f), float2(-4.0f, 0.0f), float2(0.0f, 4.0f), float2(0.0f, -4.0f),
                float2(9.0f, 0.0f), float2(-9.0f, 0.0f), float2(0.0f, 9.0f), float2(0.0f, -9.0f),
                float2(8.0f, -6.0f), float2(-8.0f, -6.0f), float2(8.0f, 6.0f), float2(-8.0f, 6.0f),
                float2(16.0f, 0.0f), float2(-16.0f, 0.0f), float2(0.0f, 16.0f), float2(0.0f, -16.0f),
                float2(14.0f, -14.0f), float2(-14.0f, -14.0f), float2(14.0f, 14.0f), float2(-14.0f, 14.0f),
                float2(28.0f, 0.0f), float2(-28.0f, 0.0f), float2(0.0f, 24.0f), float2(0.0f, -24.0f),
                float2(28.0f, -16.0f), float2(-28.0f, -16.0f), float2(28.0f, 16.0f), float2(-28.0f, 16.0f)
            };
            int ringCount = hasChromaEsc ? 28 : 12;
            bool staticOnEscSide = false;
            bool matchedChromaGhost = false;
            for (int r = 0; r < ringCount; ++r) {
                float2 puv = clamp(uv + hudRing[r] * lStep, src.clampRect.xy, src.clampRect.zw);
                if (previewHasAnchorMap) {
                    uint aBits = uint(fma(float(anchorMap.sample(previewNearestSampler, puv).r), 255.0f, 0.5f));
                    if ((aBits & 1u) == 0u) continue;
                }
                half rA = saturate(nv12Luma(lowATex.sample(previewSampler, puv).r));
                half rB = saturate(nv12Luma(lowBTex.sample(previewSampler, puv).r));
                if (abs(rA - rB) < half(0.014)) {
                    half sY = half(0.5) * (rA + rB);
                    bool lumaSideOK = (r < 12) && ((escHigh && sY > y + half(0.06)) || (escLow && sY < y - half(0.06)));
                    bool chromaSideOK = false;
                    if (hasChromaEsc && !lumaSideOK) {
                        half2 rCA = lowAChroma.sample(previewSampler, puv).rg;
                        half2 rCB = lowBChroma.sample(previewSampler, puv).rg;
                        half2 dRC = abs(rCA - rCB) * half(255.0 / 224.0);
                        if (max(dRC.x, dRC.y) < half(0.016)) {
                            half2 sC = half(0.5) * (rCA + rCB);
                            half2 sEsc = (sC - clamp(sC, bgMinC, bgMaxC)) * half(255.0 / 224.0);
                            bool cbMatch = abs(cEscVec.x) * half(1.8814) >= half(0.034)
                                && (sEsc.x * cEscVec.x > half(0.0))
                                && (abs(sEsc.x) >= abs(cEscVec.x) * half(0.85));
                            bool crMatch = abs(cEscVec.y) * half(1.4746) >= half(0.034)
                                && (sEsc.y * cEscVec.y > half(0.0))
                                && (abs(sEsc.y) >= abs(cEscVec.y) * half(0.85));
                            chromaSideOK = cbMatch || crMatch;
                        }
                    }
                    if ((lumaSideOK || chromaSideOK)
                        && (previewHasAnchorMap
                            || hasStaticContrastAnchor(
                                lowATex, lowAChroma, lowBTex, lowBChroma,
                                (floor(puv * float2(lowATex.get_width(), lowATex.get_height())) + 0.5f) * lStep,
                                lStep, chromaStaticAnchor))) {
                        staticOnEscSide = true;
                        matchedChromaGhost = chromaSideOK;
                        break;
                    }
                }
            }
            if (staticOnEscSide) {
                if (matchedChromaGhost) {
                    half2 fullCA = aChroma.sample(previewSampler, uv + u.offsets.xy).rg;
                    half2 fullCB = bChroma.sample(previewSampler, uv + u.offsets.zw).rg;
                    bgMinC = min(bgMinC, min(fullCA, fullCB));
                    bgMaxC = max(bgMaxC, max(fullCA, fullCB));
                }
                // 2) Motion-safe 4K non-static color hull at +-4px / +-8px 4K (+-2 / +-4 px 1056p)
                const float2 bgPts[8] = {
                    float2(2.0f, 0.0f), float2(-2.0f, 0.0f), float2(0.0f, 2.0f), float2(0.0f, -2.0f),
                    float2(4.0f, 0.0f), float2(-4.0f, 0.0f), float2(0.0f, 4.0f), float2(0.0f, -4.0f)
                };
                for (int k = 0; k < 8; ++k) {
                    float2 luv = clamp(uv + bgPts[k] * lStep, src.clampRect.xy, src.clampRect.zw);
                    half lA = saturate(nv12Luma(aTex.sample(previewSampler, luv).r));
                    half lB = saturate(nv12Luma(bTex.sample(previewSampler, luv).r));
                    half dLY = abs(lA - lB);
                    if (dLY >= half(0.030)) {
                        bgMinY = min(bgMinY, min(lA, lB));
                        bgMaxY = max(bgMaxY, max(lA, lB));
                    }
                    if (matchedChromaGhost) {
                        half2 lCA = aChroma.sample(previewSampler, luv + u.offsets.xy).rg;
                        half2 lCB = bChroma.sample(previewSampler, luv + u.offsets.zw).rg;
                        half2 dLC = abs(lCA - lCB) * half(255.0 / 224.0);
                        if (dLY >= half(0.030) || max(dLC.x, dLC.y) >= half(0.025)) {
                            bgMinC = min(bgMinC, min(lCA, lCB));
                            bgMaxC = max(bgMaxC, max(lCA, lCB));
                        }
                    }
                }
                half clampedY = clamp(y, bgMinY, bgMaxY);
                half escBgY = abs(y - clampedY);
                half2 clampedC = matchedChromaGhost ? clamp(outChroma, bgMinC, bgMaxC) : outChroma;
                half2 escBgCVec = abs(outChroma - clampedC) * half(255.0 / 224.0);
                half escBgC = matchedChromaGhost
                    ? max(escBgCVec.x * half(1.8814), escBgCVec.y * half(1.4746))
                    : half(0.0);
                half clampW = max(
                    escBgY >= half(0.016) ? smoothstep(half(0.016), half(0.038), escBgY) : half(0.0),
                    escBgC >= half(0.034) ? smoothstep(half(0.034), half(0.074), escBgC) : half(0.0));
                if (clampW > half(0.001)) {
                    y = mix(y, clampedY, clampW);
                    if (matchedChromaGhost) {
                        outChroma = mix(outChroma, clampedC, clampW);
                    } else {
                        half2 lAUV = lowAChroma.sample(previewSampler, uv + (identityFixPost ? u.offsets.xy : float2(0.0f))).rg;
                        half2 lBUV = lowBChroma.sample(previewSampler, uv + (identityFixPost ? u.offsets.zw : float2(0.0f))).rg;
                        half2 cClamp = clamp(outChroma, min(lAUV, lBUV), max(lAUV, lBUV));
                        outChroma = mix(outChroma, cClamp, clampW);
                    }
                }
            }
        }
    }
    half casGain = adaptiveCAS ? half(1.45) * (half(1.0) - half(0.65) * motionConf) : half(1.0);
    casGain *= (half(1.0) - half(0.88) * haloSuppressW) * (half(1.0) - vtBorderCorruptW);
    half casStrength = half(u.weights.z) * casGain * detailScale;
    if ((!extSpec || previewSpecHasCAS) && casStrength > half(0.001)) {
        float2 casStep = 0.75f / float2(lowMidTex.get_width(), lowMidTex.get_height());
        float2 uvN = motionOOBGuard ? clamp(uv + float2(0.0f, -casStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f, -casStep.y));
        float2 uvS = motionOOBGuard ? clamp(uv + float2(0.0f,  casStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f,  casStep.y));
        float2 uvE = motionOOBGuard ? clamp(uv + float2( casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2( casStep.x, 0.0f));
        float2 uvW = motionOOBGuard ? clamp(uv + float2(-casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2(-casStep.x, 0.0f));
        half n = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvN).r));
        half so = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvS).r));
        half e = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvE).r));
        half w = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvW).r));
        half mn = min(y, min(min(n, so), min(e, w)));
        half mx = max(y, max(max(n, so), max(e, w)));
        half amp = clamp(min(mn, half(1.0) - mx) / max(mx, half(1e-4)), half(0.0), half(1.0));
        half kCas = max(-casStrength * sqrt(amp), half(-0.20));
        y = clamp((y + kCas * (n + so + e + w)) / (half(1.0) + half(4.0) * kCas), mn, mx);
    }
    half effAlignedW = alignedWeight * (half(1.0) - pdTrackW);
    if (effAlignedW > half(0.001)) {
        y = mix(y, alignedY, effAlignedW);
    }
    if (pdStaticW > half(0.001)) {
        half lockW = pdStaticW * (half(1.0) - staticW);
        y = mix(y, pdStaticY, lockW);
        outChroma = mix(outChroma, pdStaticC, lockW);
    }
    if (staticW > half(0.001)) {
        half debYA = yA;
        half debYB = yB;
        if (preDebandActive) {
            debYA = debandHDR10LumaWithStep(aTex, uv, px, src.clampRect, srcTexStep, yA, false);
            debYB = debandHDR10LumaWithStep(bTex, uv, px, src.clampRect, srcTexStep, yB, false);
        }
        half rawStaticMixY = mix(debYA, debYB, tHalf);
        y = mix(y, saturate(nv12Luma(rawStaticMixY)), staticW);
        half2 staticC = (chromaJBU && !windowAA)
            ? clamp(
                sampleChromaJBU(aTex, aChroma, uv, u.offsets.xy, src.clampRect, yA, true, caUV) + (cbUV - caUV) * tHalf,
                half2(half(16.0 / 255.0)), half2(half(240.0 / 255.0)))
            : mix(caUV, cbUV, tHalf);
        outChroma = mix(outChroma, staticC, staticW);
    }
    if ((!previewUseSpec || previewSpecHasRCAS) && rcasStrength > half(0.001)) {
        half rC, rN, rS, rE, rW;
        if (max(staticW, pdStaticW) > half(0.5)) {
            rC = (staticW > half(0.5)) ? saturate(nv12Luma(mix(yA, yB, tHalf))) : pdStaticY;
            rN = saturate(nv12Luma(mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                tHalf)));
            rS = saturate(nv12Luma(mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).r,
                tHalf)));
            rE = saturate(nv12Luma(mix(
                aTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                bTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                tHalf)));
            rW = saturate(nv12Luma(mix(
                aTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                bTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).r,
                tHalf)));
        } else if (appliedMotion && motionConf > half(0.25)) {
            texture2d<half, access::sample> refTex = motionRefIsB ? bTex : aTex;
            float2 mC = motionOOBGuard ? clamp(motionUV, src.clampRect.xy, src.clampRect.zw) : motionUV;
            float2 mN = motionOOBGuard ? clamp(motionUV + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (motionUV + float2(0.0f, -pxUVStep.y));
            float2 mS = motionOOBGuard ? clamp(motionUV + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (motionUV + float2(0.0f,  pxUVStep.y));
            float2 mE = motionOOBGuard ? clamp(motionUV + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (motionUV + float2( pxUVStep.x, 0.0f));
            float2 mW = motionOOBGuard ? clamp(motionUV + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (motionUV + float2(-pxUVStep.x, 0.0f));
            rC = saturate(nv12Luma(refTex.sample(previewSampler, mC).r));
            rN = saturate(nv12Luma(refTex.sample(previewSampler, mN).r));
            rS = saturate(nv12Luma(refTex.sample(previewSampler, mS).r));
            rE = saturate(nv12Luma(refTex.sample(previewSampler, mE).r));
            rW = saturate(nv12Luma(refTex.sample(previewSampler, mW).r));
        } else {
            float2 fN = motionOOBGuard ? clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f, -pxUVStep.y));
            float2 fS = motionOOBGuard ? clamp(uv + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f,  pxUVStep.y));
            float2 fE = motionOOBGuard ? clamp(uv + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2( pxUVStep.x, 0.0f));
            float2 fW = motionOOBGuard ? clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2(-pxUVStep.x, 0.0f));
            rC = (shaderGatherOpt && !preDebandActive && !windowAA)
                ? midY
                : saturate(nv12Luma(lowMidTex.sample(previewSampler, uv).r));
            rN = saturate(nv12Luma(lowMidTex.sample(previewSampler, fN).r));
            rS = saturate(nv12Luma(lowMidTex.sample(previewSampler, fS).r));
            rE = saturate(nv12Luma(lowMidTex.sample(previewSampler, fE).r));
            rW = saturate(nv12Luma(lowMidTex.sample(previewSampler, fW).r));
        }
        half effectiveRCAS = rcasStrength;
        if (max(staticW, pdStaticW) <= half(0.5) && (!appliedMotion || motionConf <= half(0.25))) {
            effectiveRCAS *= (half(1.0) - half(0.85) * haloSuppressW) * (half(1.0) - vtBorderCorruptW);
        }
        y = previewApplyLumaRCAS(
            y, saturate(y + (rN - rC)), saturate(y + (rS - rC)),
            saturate(y + (rE - rC)), saturate(y + (rW - rC)), effectiveRCAS, applyHDRTextGuard);
    }
    return finalizeNV12PreviewOutput(
        y, outChroma, hdrMode, colorMode, px, u.split.z, ditherActive,
        useTPDFDither, smoothEnhancedHDR);
}
static inline half3 sampleBGRAPixels(
    texture2d<half, access::sample> tex, float2 uv, SourceUniforms src, bool windowAA
) {
    if (windowAA) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        return (tex.sample(previewSampler, uv0).rgb
              + tex.sample(previewSampler, uv1).rgb
              + tex.sample(previewSampler, uv2).rgb
              + tex.sample(previewSampler, uv3).rgb) * half(0.25);
    }
    return tex.sample(previewSampler, uv).rgb;
}
// Opt-in EXP-4: fused single-pass hybrid midpoint decode for 32BGRA sources (window capture),
// eliminating the full-resolution 32BGRA intermediate write/readback and CPU waitUntilCompleted()
// while leaving the 4K 420v previewHybridFragment hot path bit-exact untouched.
fragment float4 previewHybridBGRAFragment(
    PreviewVertex in [[stage_in]],
    texture2d<half, access::sample> aTex [[texture(0)]],
    texture2d<half, access::sample> bTex [[texture(1)]],
    texture2d<half, access::sample> lowATex [[texture(2)]],
    texture2d<half, access::sample> lowAChroma [[texture(3)]],
    texture2d<half, access::sample> lowBTex [[texture(4)]],
    texture2d<half, access::sample> lowBChroma [[texture(5)]],
    texture2d<half, access::sample> lowMidTex [[texture(6)]],
    texture2d<half, access::sample> lowMidChroma [[texture(7)]],
    texture2d<half, access::sample> motionDetail [[texture(8), function_constant(previewHasMotion)]],
    constant HybridPreviewUniforms &u [[buffer(0)]]
) {
    float2 px = in.position.xy;
    SourceUniforms src = u.primary;
    if (px.x < src.fitRect.x || px.x >= src.fitMax.x || px.y < src.fitRect.y || px.y >= src.fitMax.y) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    bool bt2020 = src.flags.x < -0.5f;
    uint lowHDRMode = bt2020 ? 3u : 0u;
    uint postFlags = uint(u.post.y + 0.5f);
    bool bgraParity = previewUseSpec || ((postFlags & 16u) != 0u);
    bool extSpec = previewUseSpec && previewUseExtSpec;
    bool rcasHDRTextGuard = extSpec ? previewSpecRCASHDRTextGuard : ((postFlags & 4u) != 0u);
    bool useTPDFDither = previewUseSpec ? previewSpecTPDFDither : ((postFlags & 32u) != 0u);
    bool smoothEnhancedHDR = previewUseSpec ? previewSpecSmoothEnhancedHDR : ((postFlags & 64u) != 0u);
    bool ditherActive = !previewUseSpec || previewSpecDitherEnabled;
    bool applyHDRTextGuard = bt2020 && rcasHDRTextGuard;
    float colorMode = previewUseSpec ? float(previewSpecColorMode) : src.flags.y;
    half rcasStrength = (!previewUseSpec || previewSpecHasRCAS) ? half(u.post.x) : half(0.0);
    if ((!previewUseSpec || previewSpecCompare) && u.split.x > 0.5f && px.x < u.split.y) {
        half3 orig = sampleSourcePreFinalize(aTex, aTex, src, px, false);
        if (rcasStrength > half(0.001)) {
            half3 n = sampleSourcePreFinalize(aTex, aTex, src, px + float2(0.0f, -1.0f), false);
            half3 s = sampleSourcePreFinalize(aTex, aTex, src, px + float2(0.0f, 1.0f), false);
            half3 e = sampleSourcePreFinalize(aTex, aTex, src, px + float2(1.0f, 0.0f), false);
            half3 w = sampleSourcePreFinalize(aTex, aTex, src, px + float2(-1.0f, 0.0f), false);
            orig = previewApplyRCAS(orig, n, s, e, w, rcasStrength, bt2020, rcasHDRTextGuard);
        }
        return finalizePreviewOutput(orig, colorMode, px, u.split.z, ditherActive, useTPDFDither, smoothEnhancedHDR);
    }
    float2 normalized = (px - src.fitRect.xy) * src.fitRect.zw;
    float2 uv = clamp(fma(normalized, src.uvRect.zw, src.uvRect.xy), src.clampRect.xy, src.clampRect.zw);
    uint qualityFlags = uint(u.weights.w + 0.5f);
    constexpr bool edgeRefine = true;
    constexpr bool iconEnvelope = true;
    constexpr bool adaptiveCAS = true;
    bool identityLow = previewUseSpec ? previewSpecIdentityLow : ((qualityFlags & 64u) != 0u);
    constexpr bool motionOOBGuard = true;
    constexpr bool shaderGatherOpt = true;
    constexpr bool vtBorderGuard = true;
    constexpr bool staticContourGuard = true;
    constexpr bool haloSuppress = true;
    constexpr bool bilateralFlowRescue = true;
    half tHalf = half(u.weights.x);
    float2 pxUVStep = src.fitRect.zw * src.uvRect.zw;
    bool windowAA = previewUseSpec ? previewSpecWindowAA : (u.split.w > 0.5f && src.fitMax.z > 0.0f);
    float srcPixelsPerOutPixel = windowAA ? (float(aTex.get_width()) * src.fitMax.z * 4.0f) : 1.0f;
    half detailScale = windowAA ? half(1.0f - smoothstep(1.0f, 2.0f, srcPixelsPerOutPixel)) : half(1.0);

    half4 md = half4(0.0);
    bool lowStatic = false;
    bool bilateralRescue = false;
    bool hudDisocc = false;
    if (previewHasMotion) {
        md = motionDetail.sample(previewNearestSampler, uv);
        if (md.z >= half(3.5)) md.z -= half(4.0);
        lowStatic = md.z >= half(1.5);
        if (lowStatic) md.z -= half(2.0);
        bilateralRescue = md.w >= half(3.5);
        if (bilateralRescue) md.w -= half(4.0);
        hudDisocc = !bilateralRescue && md.w >= half(1.5);
        if (hudDisocc) md.w -= half(2.0);
    } else if (u.weights.y > 0.5f) {
        half3 la = lowBlur(lowATex, lowAChroma, uv, lowHDRMode);
        half3 lb = lowBlur(lowBTex, lowBChroma, uv, lowHDRMode);
        lowStatic = length(la - lb) < half(0.012);
    }
    half staticW = half(0.0);
    half3 staticRGB = half3(0.0);
    if (lowStatic) {
        half3 ca = sampleBGRAPixels(aTex, uv, src, windowAA);
        half3 cb = sampleBGRAPixels(bTex, uv, src, windowAA);
        staticW = reverseSmoothstep(half(0.022), half(0.011), length(ca - cb));
        if (iconEnvelope && !(staticContourGuard && previewHasMotion) && staticW > half(0.001)) {
            staticW *= half(1.0) - iconEnvelopeRelease(
                lowATex, lowAChroma, lowBTex, lowBChroma, lowMidTex, lowMidChroma, uv);
        }
        staticRGB = mix(ca, cb, tHalf);
        if (staticW >= half(0.999) && !bilateralRescue) {
            half3 outStatic = staticRGB;
            if (rcasStrength > half(0.001)) {
                half3 cN = mix(
                    aTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                    bTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                    tHalf);
                half3 cS = mix(
                    aTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                    bTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                    tHalf);
                half3 cE = mix(
                    aTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                    bTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                    tHalf);
                half3 cW = mix(
                    aTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                    bTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                    tHalf);
                outStatic = previewApplyRCAS(outStatic, cN, cS, cE, cW, rcasStrength, bt2020, rcasHDRTextGuard);
            }
            return finalizePreviewOutput(
                outStatic, colorMode, px, u.split.z, ditherActive, useTPDFDither, smoothEnhancedHDR);
        }
    }

    half4 cachedMidQuad = half4(0.0);
    float2 cachedMidCenter = float2(0.0);
    float2 cachedMidFrac = float2(0.0);
    float2 cachedMidInvSize = float2(0.0);
    half midY;
    if (windowAA && srcPixelsPerOutPixel > 2.0f) {
        float2 d = src.fitMax.zw;
        float2 uv0 = clamp(uv + float2(-d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv1 = clamp(uv + float2( d.x, -d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv2 = clamp(uv + float2(-d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        float2 uv3 = clamp(uv + float2( d.x,  d.y), src.clampRect.xy, src.clampRect.zw);
        half mLuma = (lowMidTex.sample(previewSampler, uv0).r
                    + lowMidTex.sample(previewSampler, uv1).r
                    + lowMidTex.sample(previewSampler, uv2).r
                    + lowMidTex.sample(previewSampler, uv3).r) * half(0.25);
        midY = saturate(nv12Luma(mLuma));
    } else {
        bool identityOutputMatch = shaderGatherOpt && identityLow
            && abs(pxUVStep.x * float(lowMidTex.get_width()) - 1.0f) < 1e-3f
            && abs(pxUVStep.y * float(lowMidTex.get_height()) - 1.0f) < 1e-3f;
        half midRaw = identityOutputMatch
            ? lowMidTex.sample(previewSampler, uv).r
            : (bgraParity
                ? half(hybridCatmullRomQuad(
                    lowMidTex, uv, edgeRefine,
                    cachedMidQuad, cachedMidCenter, cachedMidFrac, cachedMidInvSize))
                : half(catmullRom(lowMidTex, uv, edgeRefine)));
        midY = saturate(nv12Luma(midRaw));
    }
    half2 midUV = lowMidChroma.sample(previewSampler, uv).rg;
    half vtBorderCorruptW = vtBorderGuard
        ? previewVTVerticalBorderGuard(
            lowATex, lowAChroma, lowBTex, lowBChroma, lowMidTex, uv, float2(0.0f), tHalf, midY, midUV)
        : half(0.0);

    half2 cbcr = fma(midUV, half(255.0 / 224.0), half(-128.0 / 224.0));
    if (!previewHasMotion) {
        half y = midY;
        half casGain = (adaptiveCAS ? half(1.45) : half(1.0)) * (half(1.0) - vtBorderCorruptW);
        half casStrength = half(u.weights.z) * casGain * detailScale;
        if ((!extSpec || previewSpecHasCAS) && casStrength > half(0.001)) {
            float2 casStep = 0.75f / float2(lowMidTex.get_width(), lowMidTex.get_height());
            float2 uvN = motionOOBGuard ? clamp(uv + float2(0.0f, -casStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f, -casStep.y));
            float2 uvS = motionOOBGuard ? clamp(uv + float2(0.0f,  casStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f,  casStep.y));
            float2 uvE = motionOOBGuard ? clamp(uv + float2( casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2( casStep.x, 0.0f));
            float2 uvW = motionOOBGuard ? clamp(uv + float2(-casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2(-casStep.x, 0.0f));
            half n = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvN).r));
            half so = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvS).r));
            half e = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvE).r));
            half w = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvW).r));
            half mn = min(y, min(min(n, so), min(e, w)));
            half mx = max(y, max(max(n, so), max(e, w)));
            half amp = clamp(min(mn, half(1.0) - mx) / max(mx, half(1e-4)), half(0.0), half(1.0));
            half kCas = max(-casStrength * sqrt(amp), half(-0.20));
            y = clamp((y + kCas * (n + so + e + w)) / (half(1.0) + half(4.0) * kCas), mn, mx);
        }
        half3 color;
        if (bgraParity && rcasStrength > half(0.001) && staticW > half(0.5)) {
            color = decodeYCbCr(y, cbcr, lowHDRMode);
            color = mix(color, staticRGB, staticW);
            half3 cN = mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cS = mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cE = mix(
                aTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cW = mix(
                aTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            color = previewApplyRCAS(color, cN, cS, cE, cW, rcasStrength, bt2020, rcasHDRTextGuard);
        } else {
            if (rcasStrength > half(0.001) && staticW <= half(0.5)) {
                float2 fN = motionOOBGuard ? clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f, -pxUVStep.y));
                float2 fS = motionOOBGuard ? clamp(uv + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw) : (uv + float2(0.0f,  pxUVStep.y));
                float2 fE = motionOOBGuard ? clamp(uv + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2( pxUVStep.x, 0.0f));
                float2 fW = motionOOBGuard ? clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw) : (uv + float2(-pxUVStep.x, 0.0f));
                half rC = (shaderGatherOpt && !windowAA) ? midY : saturate(nv12Luma(lowMidTex.sample(previewSampler, uv).r));
                half rN = saturate(nv12Luma(lowMidTex.sample(previewSampler, fN).r));
                half rS = saturate(nv12Luma(lowMidTex.sample(previewSampler, fS).r));
                half rE = saturate(nv12Luma(lowMidTex.sample(previewSampler, fE).r));
                half rW = saturate(nv12Luma(lowMidTex.sample(previewSampler, fW).r));
                half effectiveRCAS = rcasStrength * (half(1.0) - vtBorderCorruptW);
                y = previewApplyLumaRCAS(
                    y, saturate(y + (rN - rC)), saturate(y + (rS - rC)),
                    saturate(y + (rE - rC)), saturate(y + (rW - rC)), effectiveRCAS, applyHDRTextGuard);
            }
            color = decodeYCbCr(y, cbcr, lowHDRMode);
            if (staticW > half(0.001)) {
                color = mix(color, staticRGB, staticW);
            }
        }
        return finalizePreviewOutput(
            color, colorMode, px, u.split.z, ditherActive, useTPDFDither, smoothEnhancedHDR);
    }

    // Motion-guided BGRA detail transfer (M6a: PLAYGLIDE_WINDOW_HYBRID_ME).
    half3 midpoint = decodeYCbCr(midY, cbcr, lowHDRMode);
    half3 color = midpoint;
    half motionConf = half(0.0);
    bool appliedMotion = false;
    bool motionRefIsB = false;
    float2 motionUV = uv;
    if (!identityLow && !windowAA) {
        float2 mdCenter, mdFrac, p00, p10, p01, p11;
        half l00, l10, l01, l11;
        if (bgraParity && previewUseSpec && previewSpecSameMotionLowSize) {
            mdCenter = cachedMidCenter;
            mdFrac = cachedMidFrac;
            p00 = mdCenter * cachedMidInvSize;
            p10 = (mdCenter + float2(1.0f, 0.0f)) * cachedMidInvSize;
            p01 = (mdCenter + float2(0.0f, 1.0f)) * cachedMidInvSize;
            p11 = (mdCenter + float2(1.0f, 1.0f)) * cachedMidInvSize;
            l00 = saturate(nv12Luma(cachedMidQuad.w));
            l10 = saturate(nv12Luma(cachedMidQuad.z));
            l01 = saturate(nv12Luma(cachedMidQuad.x));
            l11 = saturate(nv12Luma(cachedMidQuad.y));
        } else {
            float2 mdSize = float2(motionDetail.get_width(), motionDetail.get_height());
            float2 mdPos = uv * mdSize;
            mdCenter = floor(mdPos - 0.5f) + 0.5f;
            mdFrac = mdPos - mdCenter;
            p00 = mdCenter / mdSize;
            p10 = (mdCenter + float2(1.0f, 0.0f)) / mdSize;
            p01 = (mdCenter + float2(0.0f, 1.0f)) / mdSize;
            p11 = (mdCenter + float2(1.0f, 1.0f)) / mdSize;
            l00 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p00).r));
            l10 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p10).r));
            l01 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p01).r));
            l11 = saturate(nv12Luma(lowMidTex.sample(previewSampler, p11).r));
        }
        half lRange = max(max(l00, l10), max(l01, l11)) - min(min(l00, l10), min(l01, l11));
        if (lRange > half(0.02)) {
            float d00 = abs(float(midY - l00)) + 0.015f * length(mdFrac);
            float d10 = abs(float(midY - l10)) + 0.015f * length(mdFrac - float2(1.0f, 0.0f));
            float d01 = abs(float(midY - l01)) + 0.015f * length(mdFrac - float2(0.0f, 1.0f));
            float d11 = abs(float(midY - l11)) + 0.015f * length(mdFrac - float2(1.0f, 1.0f));
            float2 bestUV = p00;
            float bestD = d00;
            if (d10 < bestD) { bestD = d10; bestUV = p10; }
            if (d01 < bestD) { bestD = d01; bestUV = p01; }
            if (d11 < bestD) { bestUV = p11; }
            md = motionDetail.sample(previewNearestSampler, bestUV);
            if (md.z >= half(3.5)) md.z -= half(4.0);
            if (md.z >= half(1.5)) md.z -= half(2.0);
            bilateralRescue = md.w >= half(3.5);
            if (bilateralRescue) md.w -= half(4.0);
            hudDisocc = !bilateralRescue && md.w >= half(1.5);
            if (hudDisocc) md.w -= half(2.0);
        }
    }
    half wA = md.z;
    half wB = md.w;
    float t = u.weights.x;
    float2 bestDUV = float2(md.xy);
    float2 uvA = uv + t * bestDUV;
    float2 uvB = uv - (1.0f - t) * bestDUV;
    bool inBoundsA = true;
    bool inBoundsB = true;
    if (motionOOBGuard) {
        float2 uvMaxBound = src.uvRect.xy + src.uvRect.zw;
        inBoundsA = !(any(uvA < src.uvRect.xy) || any(uvA > uvMaxBound));
        inBoundsB = !(any(uvB < src.uvRect.xy) || any(uvB > uvMaxBound));
        if (!inBoundsA) wA = half(0.0);
        if (!inBoundsB) wB = half(0.0);
        uvA = clamp(uvA, src.clampRect.xy, src.clampRect.zw);
        uvB = clamp(uvB, src.clampRect.xy, src.clampRect.zw);
    }
    if (wA + wB > half(0.02)) {
        appliedMotion = true;
        half wa = half(1.0 - t) * wA;
        half wb = half(t) * wB;
        half invWAB = half(1.0) / max(wa + wb, half(1e-4));
        half conf = max(wA, wB) * detailScale;
        motionConf = conf;
        motionRefIsB = wb > wa;
        motionUV = motionRefIsB ? uvB : uvA;
        half3 srcA = midpoint, srcB = midpoint;
        half3 baseA = midpoint, baseB = midpoint;
        half3 hiA = half3(0.0), hiB = half3(0.0);
        if (wA > half(0.01)) {
            srcA = sampleBGRAPixels(aTex, uvA, src, windowAA);
            half2 lAUV = fma(lowAChroma.sample(previewSampler, uvA).rg, half(255.0 / 224.0), half(-128.0 / 224.0));
            baseA = decodeYCbCr(saturate(nv12Luma(lowATex.sample(previewSampler, uvA).r)), lAUV, lowHDRMode);
            hiA = srcA - baseA;
        }
        if (wB > half(0.01)) {
            srcB = sampleBGRAPixels(bTex, uvB, src, windowAA);
            half2 lBUV = fma(lowBChroma.sample(previewSampler, uvB).rg, half(255.0 / 224.0), half(-128.0 / 224.0));
            baseB = decodeYCbCr(saturate(nv12Luma(lowBTex.sample(previewSampler, uvB).r)), lBUV, lowHDRMode);
            hiB = srcB - baseB;
        }
        half3 baseColor = midpoint;
        bool rejectUncontaminatedDisocc = false;
        bool verifiedHUDDisocc = false;
        bool singleSidedHUD = staticContourGuard
            && ((wB > half(0.70) && wA < half(0.05)) || (wA > half(0.70) && wB < half(0.05)));
        if (singleSidedHUD) {
            half pullB = half(0.0);
            half pullA = half(0.0);
            half baseBY = midY;
            half baseAY = midY;
            if (bgraParity) {
                if (wB > half(0.70) && wA < half(0.05)) {
                    baseBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uvB).r));
                    pullB = wB * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseBY))) * half(0.45);
                } else if (wA > half(0.70) && wB < half(0.05)) {
                    baseAY = saturate(nv12Luma(lowATex.sample(previewSampler, uvA).r));
                    pullA = wA * (half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseAY))) * half(0.45);
                }
            }
            half curAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
            half curBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
            half2 curAUV = lowAChroma.sample(previewSampler, uv).rg;
            half2 curBUV = lowBChroma.sample(previewSampler, uv).rg;
            half3 midC3 = half3(midY, midUV * half(255.0 / 224.0));
            half3 curMin3 = half3(min(curAY, curBY), min(curAUV, curBUV) * half(255.0 / 224.0));
            half3 curMax3 = half3(max(curAY, curBY), max(curAUV, curBUV) * half(255.0 / 224.0));
            half3 escVec = midC3 - clamp(midC3, curMin3, curMax3);
            if (wB > half(0.70) && wA < half(0.05)) {
                if (inBoundsA) {
                    half occA = abs(lowATex.sample(previewSampler, uvA).r - lowBTex.sample(previewSampler, uvA).r)
                        * half(255.0 / 219.0);
                    if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                        half localBaseBY = bgraParity ? baseBY : saturate(nv12Luma(lowBTex.sample(previewSampler, uvB).r));
                        half2 baseBUV = lowBChroma.sample(previewSampler, uvB).rg;
                        half hudY = saturate(nv12Luma(lowATex.sample(previewSampler, uvA).r));
                        half2 hudUV = lowAChroma.sample(previewSampler, uvA).rg;
                        half3 baseC3 = half3(localBaseBY, baseBUV * half(255.0 / 224.0));
                        half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                        half3 vMid = midC3 - baseC3;
                        half3 vHud = hudC3 - baseC3;
                        half hLen = length(vHud);
                        half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                        half escCheck = hudDisocc
                            ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                            : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                        if (escCheck >= half(0.028) && toward >= half(0.025)) {
                            pullB = bgraParity ? max(pullB, wB) : wB;
                            verifiedHUDDisocc = true;
                        } else if (hudDisocc
                            && max(abs(midY - localBaseBY), max(abs(midUV.x - baseBUV.x), abs(midUV.y - baseBUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                            rejectUncontaminatedDisocc = true;
                            pullB = half(0.0);
                        }
                    }
                }
                baseColor = mix(midpoint, baseB, pullB);
            } else if (wA > half(0.70) && wB < half(0.05)) {
                if (inBoundsB) {
                    half occB = abs(lowATex.sample(previewSampler, uvB).r - lowBTex.sample(previewSampler, uvB).r)
                        * half(255.0 / 219.0);
                    if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                        half localBaseAY = bgraParity ? baseAY : saturate(nv12Luma(lowATex.sample(previewSampler, uvA).r));
                        half2 baseAUV = lowAChroma.sample(previewSampler, uvA).rg;
                        half hudY = saturate(nv12Luma(lowBTex.sample(previewSampler, uvB).r));
                        half2 hudUV = lowBChroma.sample(previewSampler, uvB).rg;
                        half3 baseC3 = half3(localBaseAY, baseAUV * half(255.0 / 224.0));
                        half3 hudC3 = half3(hudY, hudUV * half(255.0 / 224.0));
                        half3 vMid = midC3 - baseC3;
                        half3 vHud = hudC3 - baseC3;
                        half hLen = length(vHud);
                        half toward = hLen > half(0.04) ? dot(vMid, vHud) / hLen : half(0.0);
                        half escCheck = hudDisocc
                            ? (hLen > half(0.04) ? dot(escVec, vHud) / hLen : half(0.0))
                            : max(abs(escVec.x), max(abs(escVec.y), abs(escVec.z)));
                        if (escCheck >= half(0.028) && toward >= half(0.025)) {
                            pullA = bgraParity ? max(pullA, wA) : wA;
                            verifiedHUDDisocc = true;
                        } else if (hudDisocc
                            && max(abs(midY - localBaseAY), max(abs(midUV.x - baseAUV.x), abs(midUV.y - baseAUV.y)) * half(255.0 / 224.0)) >= half(0.045)) {
                            rejectUncontaminatedDisocc = true;
                            pullA = half(0.0);
                        }
                    }
                }
                baseColor = mix(midpoint, baseA, pullA);
            }
        }
        if (!rejectUncontaminatedDisocc) {
            half3 detail = (hiA * wa + hiB * wb) * invWAB;
            half detailGain = half(1.0);
            if (!bgraParity) {
                if (haloSuppress && !verifiedHUDDisocc && min(wA, wB) < half(0.12)) {
                    half biRamp = smoothstep(half(0.02), half(0.12), min(wA, wB));
                    half3 singleBase = wb > wa ? baseB : baseA;
                    half tightSingleAgree = reverseSmoothstep(half(0.028), half(0.008), length(midpoint - singleBase)) * half(0.65);
                    detailGain = mix(tightSingleAgree, half(1.0), biRamp);
                }
            } else {
                half singleSideBilateral = (haloSuppress && !verifiedHUDDisocc)
                    ? smoothstep(half(0.05), half(0.25), min(wA, wB))
                    : half(1.0);
                if (singleSideBilateral < half(0.999)) {
                    half3 singleBase = wb > wa ? baseB : baseA;
                    half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), length(midpoint - singleBase));
                    detailGain = mix(singleAgree, half(1.0), singleSideBilateral);
                }
            }
            half3 envMin = min(midpoint, min(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
            half3 envMax = max(midpoint, max(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
            color = clamp(baseColor + conf * detailGain * detail, envMin, envMax);
            if (bilateralFlowRescue && bilateralRescue && wA > half(0.02) && wB > half(0.02)) {
                half3 dRGB = abs(srcA - srcB);
                half errFull = max(dRGB.r, max(dRGB.g, dRGB.b));
                bool isSameSelectAndLow = (extSpec && previewSpecSameMotionLowSize)
                    ? true
                    : (motionDetail.get_width() == lowMidTex.get_width()
                        && motionDetail.get_height() == lowMidTex.get_height());
                half agreeHi = isSameSelectAndLow ? half(0.048) : half(0.085);
                half agreeLo = isSameSelectAndLow ? half(0.016) : half(0.030);
                half agreeFull = reverseSmoothstep(agreeHi, agreeLo, errFull);
                half biW = min(wA, wB) * agreeFull * detailScale;
                color = mix(color, mix(srcA, srcB, tHalf), biW);
                motionConf = max(motionConf, biW);
            }
        }
        if (staticContourGuard && staticW > half(0.001) && min(wA, wB) > half(0.35)) {
            half3 movRGB = mix(srcA, srcB, tHalf);
            half movSup = smoothstep(half(0.35), half(0.75), min(wA, wB))
                * smoothstep(half(0.025), half(0.075), length(movRGB - staticRGB));
            staticW *= half(1.0) - movSup;
        }
    }

    half haloSuppressW = half(0.0);
    if (haloSuppress && !lowStatic && motionConf < half(0.35)) {
        half lowAY = saturate(nv12Luma(lowATex.sample(previewSampler, uv).r));
        half lowBY = saturate(nv12Luma(lowBTex.sample(previewSampler, uv).r));
        half frameDiff = abs(lowAY - lowBY);
        half midEscape = max(half(0.0), max(min(lowAY, lowBY) - midY, midY - max(lowAY, lowBY)));
        half lowConf = half(1.0) - smoothstep(half(0.05), half(0.35), motionConf);
        haloSuppressW = lowConf
            * smoothstep(half(0.045), half(0.14), frameDiff)
            * smoothstep(half(0.025), half(0.075), midEscape);
    }
    half casGain = adaptiveCAS ? half(1.45) * (half(1.0) - half(0.65) * motionConf) : half(1.0);
    casGain *= (half(1.0) - half(0.88) * haloSuppressW) * (half(1.0) - vtBorderCorruptW);
    half casStrength = half(u.weights.z) * casGain * detailScale;
    if ((!extSpec || previewSpecHasCAS) && casStrength > half(0.001)) {
        float2 casStep = 0.75f / float2(lowMidTex.get_width(), lowMidTex.get_height());
        float2 uvN = clamp(uv + float2(0.0f, -casStep.y), src.clampRect.xy, src.clampRect.zw);
        float2 uvS = clamp(uv + float2(0.0f,  casStep.y), src.clampRect.xy, src.clampRect.zw);
        float2 uvE = clamp(uv + float2( casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw);
        float2 uvW = clamp(uv + float2(-casStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw);
        half n = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvN).r));
        half so = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvS).r));
        half e = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvE).r));
        half w = saturate(nv12Luma(lowMidTex.sample(previewSampler, uvW).r));
        half casCenterY = bgraParity
            ? dot(color, bt2020 ? half3(0.2627, 0.6780, 0.0593) : half3(0.2126, 0.7152, 0.0722))
            : midY;
        half mn = min(casCenterY, min(min(n, so), min(e, w)));
        half mx = max(casCenterY, max(max(n, so), max(e, w)));
        half amp = clamp(min(mn, half(1.0) - mx) / max(mx, half(1e-4)), half(0.0), half(1.0));
        half kCas = max(-casStrength * sqrt(amp), half(-0.20));
        half casY = clamp((casCenterY + kCas * (n + so + e + w)) / (half(1.0) + half(4.0) * kCas), mn, mx);
        color = saturate(color + half3(casY - casCenterY));
    }
    if (staticW > half(0.001)) {
        color = mix(color, staticRGB, staticW);
    }
    if (rcasStrength > half(0.001)) {
        if (staticW > half(0.5)) {
            half3 cN = mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cS = mix(
                aTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(0.0f, pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cE = mix(
                aTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            half3 cW = mix(
                aTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                bTex.sample(previewSampler, clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb,
                tHalf);
            color = previewApplyRCAS(color, cN, cS, cE, cW, rcasStrength, bt2020, rcasHDRTextGuard);
        } else if (appliedMotion && motionConf > half(0.25)) {
            texture2d<half, access::sample> refTex = motionRefIsB ? bTex : aTex;
            half3 cC = refTex.sample(previewSampler, clamp(motionUV, src.clampRect.xy, src.clampRect.zw)).rgb;
            half3 cN = refTex.sample(previewSampler, clamp(motionUV + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb;
            half3 cS = refTex.sample(previewSampler, clamp(motionUV + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw)).rgb;
            half3 cE = refTex.sample(previewSampler, clamp(motionUV + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb;
            half3 cW = refTex.sample(previewSampler, clamp(motionUV + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw)).rgb;
            color = previewApplyRCAS(
                color, saturate(color + (cN - cC)), saturate(color + (cS - cC)),
                saturate(color + (cE - cC)), saturate(color + (cW - cC)), rcasStrength, bt2020, rcasHDRTextGuard);
        } else {
            float2 fN = clamp(uv + float2(0.0f, -pxUVStep.y), src.clampRect.xy, src.clampRect.zw);
            float2 fS = clamp(uv + float2(0.0f,  pxUVStep.y), src.clampRect.xy, src.clampRect.zw);
            float2 fE = clamp(uv + float2( pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw);
            float2 fW = clamp(uv + float2(-pxUVStep.x, 0.0f), src.clampRect.xy, src.clampRect.zw);
            half rC = (shaderGatherOpt && !windowAA) ? midY : saturate(nv12Luma(lowMidTex.sample(previewSampler, uv).r));
            half rN = saturate(nv12Luma(lowMidTex.sample(previewSampler, fN).r));
            half rS = saturate(nv12Luma(lowMidTex.sample(previewSampler, fS).r));
            half rE = saturate(nv12Luma(lowMidTex.sample(previewSampler, fE).r));
            half rW = saturate(nv12Luma(lowMidTex.sample(previewSampler, fW).r));
            half effectiveRCAS = rcasStrength * (half(1.0) - half(0.85) * haloSuppressW) * (half(1.0) - vtBorderCorruptW);
            half lumaOut = previewApplyLumaRCAS(
                midY, saturate(midY + (rN - rC)), saturate(midY + (rS - rC)),
                saturate(midY + (rE - rC)), saturate(midY + (rW - rC)), effectiveRCAS, applyHDRTextGuard);
            color = saturate(color + half3(lumaOut - midY));
        }
    }
    return finalizePreviewOutput(
        color, colorMode, px, u.split.z, ditherActive, useTPDFDither, smoothEnhancedHDR);
}
