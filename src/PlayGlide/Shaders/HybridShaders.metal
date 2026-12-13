#include <metal_stdlib>
using namespace metal;
constant bool nv12 [[function_constant(0)]];
constant bool hasMotion [[function_constant(1)]];
constant bool hasForwardMotion [[function_constant(2)]];
constant bool exactTwoX [[function_constant(3)]];
constant bool sampleMid [[function_constant(4)]];
constant bool hybridChromaticRescue [[function_constant(10)]];
constant bool hybridChromaticRescueActive = sampleMid &&
    (is_function_constant_defined(hybridChromaticRescue) ? hybridChromaticRescue : false);
constant bool selectUseSpec [[function_constant(5)]];
constant uint selectSpecFlags [[function_constant(6)]];
constant bool selectSpecRestoreStatic [[function_constant(7)]];
constant bool selectUseAnchorMap [[function_constant(8)]];
constant bool anchorChromaContrast [[function_constant(9)]];
static constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
static constexpr sampler nearestSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
static inline half nv12Luma(half luma) {
    return fma(luma, half(255.0 / 219.0), half(-16.0 / 219.0));
}
static inline half3 nv12FromY(half y, half2 chroma) {
    half2 cbcr = fma(chroma, half(255.0 / 224.0), half(-128.0 / 224.0));
    return saturate(half3(
        fma(half(1.5748), cbcr.y, y),
        fma(half(-0.468124), cbcr.y, fma(half(-0.187324), cbcr.x, y)),
        fma(half(1.8556), cbcr.x, y)));
}
static inline half3 decodeLowYCbCr(half y, half2 cbcr, uint hdrMode) {
    if (hdrMode == 3u) {
        // Strict ITU-R BT.2100 / BT.2020 non-constant-luminance PQ decode without chroma boost or gamma crush.
        half yClamped = saturate(y);
        return saturate(half3(
            fma(half(1.4746), cbcr.y, yClamped),
            fma(half(-0.5713531), cbcr.y, fma(half(-0.1645531), cbcr.x, yClamped)),
            fma(half(1.8814), cbcr.x, yClamped)));
    }
    if (hdrMode >= 1u) {
        half yPos = max(half(0.0), y);
        half yAnchored;
        half2 cBoost;
        if (hdrMode == 2u) {
            half t = saturate(yPos * half(1.0 / 0.08));
            yAnchored = yPos * mix(half(0.25), half(1.0), t);
            cBoost = cbcr * mix(half(0.75), half(1.12), t);
        } else {
            yAnchored = max(half(0.0), (yPos - half(0.042)) * half(1.0 / 0.958));
            cBoost = cbcr * half(1.12);
        }
        half3 rgb = saturate(half3(
            fma(half(1.4746), cBoost.y, yAnchored),
            fma(half(-0.57135), cBoost.y, fma(half(-0.16455), cBoost.x, yAnchored)),
            fma(half(1.8814), cBoost.x, yAnchored)));
        return saturate(powr(rgb, half3(1.10)));
    }
    return saturate(half3(
        fma(half(1.5748), cbcr.y, y),
        fma(half(-0.468124), cbcr.y, fma(half(-0.187324), cbcr.x, y)),
        fma(half(1.8556), cbcr.x, y)));
}
static inline half3 nv12Color(half luma, half2 chroma, uint hdrMode = 0u) {
    if (hdrMode == 0u) return nv12FromY(nv12Luma(luma), chroma);
    half2 cbcr = fma(chroma, half(255.0 / 224.0), half(-128.0 / 224.0));
    return decodeLowYCbCr(nv12Luma(luma), cbcr, hdrMode);
}
static inline half3 sourceColor(texture2d<half, access::sample> image, texture2d<half, access::sample> chroma,
                         float2 uv, float2 offset, uint hdrMode = 0u) {
    half3 value = image.sample(linearSampler, uv).rgb;
    if (!nv12) return value;
    return nv12Color(value.r, chroma.sample(linearSampler, uv + offset).rg, hdrMode);
}
static inline half reverseSmoothstep(half hi, half lo, half x) {
    return half(1.0) - smoothstep(lo, hi, x);
}
static inline bool uvInBounds(float2 p) {
    return all(p >= 0.0f) && all(p <= 1.0f);
}
static inline half casLuma(half rawY, uint hdrMode) {
    half y = saturate(nv12Luma(rawY));
    if (hdrMode == 0u || hdrMode == 3u) return y;
    half yAnchored;
    if (hdrMode == 2u) {
        half t = saturate(y * half(1.0 / 0.08));
        yAnchored = y * mix(half(0.25), half(1.0), t);
    } else {
        yAnchored = max(half(0.0), (y - half(0.042)) * half(1.0 / 0.958));
    }
    return saturate(powr(yAnchored, half(1.10)));
}
// Low-frequency color over about three downscaled pixels; ignores moire that VT adds to fine detail.
static inline half3 lowBlur(texture2d<half, access::sample> luma, texture2d<half, access::sample> chroma,
                     float2 uv, uint hdrMode = 0u) {
    float2 step = 1.0f / float2(luma.get_width(), luma.get_height());
    half y = (luma.sample(linearSampler, uv + float2(-step.x, -step.y)).r
            + luma.sample(linearSampler, uv + float2(step.x, -step.y)).r
            + luma.sample(linearSampler, uv + float2(-step.x, step.y)).r
            + luma.sample(linearSampler, uv + float2(step.x, step.y)).r) * half(0.25);
    if (hdrMode == 0u) return nv12Color(y, chroma.sample(linearSampler, uv).rg);
    half2 cbcr = fma(chroma.sample(linearSampler, uv).rg, half(255.0 / 224.0), half(-128.0 / 224.0));
    return decodeLowYCbCr(nv12Luma(y), cbcr, hdrMode);
}
// Local 3x3 envelope breakout with low-contrast background gating: VT blur on static fine text stays
// inside or adjacent to high-contrast 3x3 extrema (rangeY/rangeC large -> 0 release), while a fast-moving
// icon gliding across a smooth static background breaks out of the local [min3x3, max3x3] envelope.
static inline half iconEnvelopeRelease(
    texture2d<half, access::sample> lowA, texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowB, texture2d<half, access::sample> lowBChroma,
    texture2d<half, access::sample> lowMid, texture2d<half, access::sample> lowMidChroma,
    float2 uv
) {
    // Exact center early-out: neighbor extrema can only widen [min, max], so if the center
    // midpoint sample already lies within the breakout thresholds of lowA/lowB at uv, the full
    // 3x3 + +/-2 envelope is mathematically guaranteed to return 0.0.
    half midY = saturate(nv12Luma(lowMid.sample(linearSampler, uv).r));
    half a0 = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
    half b0 = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
    half minY = min(a0, b0);
    half maxY = max(a0, b0);
    half2 midC = lowMidChroma.sample(linearSampler, uv).rg;
    half2 ca0 = lowAChroma.sample(linearSampler, uv).rg;
    half2 cb0 = lowBChroma.sample(linearSampler, uv).rg;
    half2 minC = min(ca0, cb0);
    half2 maxC = max(ca0, cb0);
    half centerLumaBreak = max(half(0.0), max(minY - midY, midY - maxY));
    half2 centerChromaOver = max(half2(0.0), max(minC - midC, midC - maxC)) * half(255.0 / 224.0);
    if (centerLumaBreak <= half(0.065) && length(centerChromaOver) <= half(0.055)) {
        return half(0.0);
    }
    float2 lStep = 1.0f / float2(lowA.get_width(), lowA.get_height());
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 p = uv + float2(float(dx), float(dy)) * lStep;
            half ya = saturate(nv12Luma(lowA.sample(linearSampler, p).r));
            half yb = saturate(nv12Luma(lowB.sample(linearSampler, p).r));
            minY = min(minY, min(ya, yb));
            maxY = max(maxY, max(ya, yb));
        }
    }
    // Include +/-2 cardinal neighbors to cover VT's 2-texel blur footprint around static fine text.
    const float2 haloOffsets[4] = {
        float2(-2.0f, 0.0f), float2(2.0f, 0.0f), float2(0.0f, -2.0f), float2(0.0f, 2.0f)
    };
    for (int i = 0; i < 4; ++i) {
        float2 p = uv + haloOffsets[i] * lStep;
        half ya = saturate(nv12Luma(lowA.sample(linearSampler, p).r));
        half yb = saturate(nv12Luma(lowB.sample(linearSampler, p).r));
        minY = min(minY, min(ya, yb));
        maxY = max(maxY, max(ya, yb));
    }
    half rangeY = maxY - minY;
    if (rangeY >= half(0.08)) return half(0.0);
    float2 cStep = 1.0f / float2(lowAChroma.get_width(), lowAChroma.get_height());
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 p = uv + float2(float(dx), float(dy)) * cStep;
            half2 ca = lowAChroma.sample(linearSampler, p).rg;
            half2 cb = lowBChroma.sample(linearSampler, p).rg;
            minC = min(minC, min(ca, cb));
            maxC = max(maxC, max(ca, cb));
        }
    }
    half2 rangeC = (maxC - minC) * half(255.0 / 224.0);
    half maxRangeC = max(rangeC.x, rangeC.y);
    if (maxRangeC >= half(0.07)) return half(0.0);
    half lumaBreak = max(half(0.0), max(minY - midY, midY - maxY));
    half2 chromaOver = max(half2(0.0), max(minC - midC, midC - maxC)) * half(255.0 / 224.0);
    half chromaBreak = length(chromaOver);
    half bgSmooth = (half(1.0) - smoothstep(half(0.03), half(0.08), rangeY))
        * (half(1.0) - smoothstep(half(0.03), half(0.07), maxRangeC));
    half breakout = max(
        smoothstep(half(0.065), half(0.14), lumaBreak),
        smoothstep(half(0.055), half(0.12), chromaBreak));
    return bgSmooth * breakout;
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
// Catmull-Rom from nine bilinear taps with 2x2 neighborhood anti-ringing clamp.
static inline float catmullRom(texture2d<half, access::sample> image, float2 uv, bool gatherOpt = true) {
    float2 size = float2(image.get_width(), image.get_height());
    float2 position = uv * size;
    float2 center = floor(position - 0.5f) + 0.5f;
    float2 f = position - center;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 p0 = (center - 1.0f) / size, p12 = (center + w2 / w12) / size, p3 = (center + 2.0f) / size;
    float result = float(image.sample(linearSampler, float2(p0.x, p0.y)).r) * w0.x * w0.y;
    result += float(image.sample(linearSampler, float2(p12.x, p0.y)).r) * w12.x * w0.y;
    result += float(image.sample(linearSampler, float2(p3.x, p0.y)).r) * w3.x * w0.y;
    result += float(image.sample(linearSampler, float2(p0.x, p12.y)).r) * w0.x * w12.y;
    result += float(image.sample(linearSampler, float2(p12.x, p12.y)).r) * w12.x * w12.y;
    result += float(image.sample(linearSampler, float2(p3.x, p12.y)).r) * w3.x * w12.y;
    result += float(image.sample(linearSampler, float2(p0.x, p3.y)).r) * w0.x * w3.y;
    result += float(image.sample(linearSampler, float2(p12.x, p3.y)).r) * w12.x * w3.y;
    result += float(image.sample(linearSampler, float2(p3.x, p3.y)).r) * w3.x * w3.y;
    float lo, hi;
    if (gatherOpt) {
        half4 g = image.gather(linearSampler, (center + 0.5f) / size, int2(0), component::x);
        lo = float(min(min(g.x, g.y), min(g.z, g.w)));
        hi = float(max(max(g.x, g.y), max(g.z, g.w)));
    } else {
        float2 c00 = center / size;
        float2 c11 = (center + 1.0f) / size;
        float s00 = float(image.sample(nearestSampler, float2(c00.x, c00.y)).r);
        float s10 = float(image.sample(nearestSampler, float2(c11.x, c00.y)).r);
        float s01 = float(image.sample(nearestSampler, float2(c00.x, c11.y)).r);
        float s11 = float(image.sample(nearestSampler, float2(c11.x, c11.y)).r);
        lo = min(min(s00, s10), min(s01, s11));
        hi = max(max(s00, s10), max(s01, s11));
    }
    return clamp(result, lo, hi);
}
// Edge-aware weighted 5-tap patch mismatch so cross taps across a sharp object silhouette
// do not corrupt motion-vector selection at the 1-pixel boundary.
static inline half patchDiff(texture2d<half, access::sample> img, float2 uv, float2 step,
                      half m0, half m1, half m2, half m3, half m4,
                      half wg1, half wg2, half wg3, half wg4, half invW) {
    half d = abs(img.sample(linearSampler, uv).r - m0);
    d += wg1 * abs(img.sample(linearSampler, uv + float2(step.x, 0.0f)).r - m1);
    d += wg2 * abs(img.sample(linearSampler, uv - float2(step.x, 0.0f)).r - m2);
    d += wg3 * abs(img.sample(linearSampler, uv + float2(0.0f, step.y)).r - m3);
    d += wg4 * abs(img.sample(linearSampler, uv - float2(0.0f, step.y)).r - m4);
    return d * invW;
}
// Bit-level IEEE 754 exponent checks survive Metal's default fast-math optimization.
static inline bool isFiniteHalf2(half2 value) {
    return (as_type<ushort>(value.x) & 0x7C00u) != 0x7C00u
        && (as_type<ushort>(value.y) & 0x7C00u) != 0x7C00u;
}
static inline bool isFiniteMotion(half2 raw, float2 value, bool safeFinite) {
    if (safeFinite) return isFiniteHalf2(raw);
    return isfinite(value.x) && isfinite(value.y);
}
// ITU-R BT.2100-2 Table 6 NCL R'G'B' Chebyshev contrast: recovers full signal edge contrast when
// saturated low-luma UI edges split across Y' and Cb/Cr under BT.2020/ST.2084 PQ (ITU-R BT.2087).
static inline half bt2100RGBContrast(half dY, half2 dC) {
    half dR = abs(fma(half(1.4746), dC.y, dY));
    half dG = abs(fma(half(-0.57135), dC.y, fma(half(-0.16455), dC.x, dY)));
    half dB = abs(fma(half(1.8814), dC.x, dY));
    return max(dR, max(dG, dB));
}
// Verifies whether a low-res static candidate sits on a genuine stationary high-contrast HUD/UI
// structure rather than an accidental zero-crossing or flat sky separated from a static silhouette
// by a moving gap. Walks 4 connected cardinal rays, stopping each ray at its first non-static step
// (with one half-backstep so 1-texel static borders have zero blind spots). Returns:
//   0u = no static contrast anchor,
//   1u = luma-only static contrast anchor (|dY| >= 0.10 without a chromatic edge),
//   2u = ITU-R BT.2100-2 Table 6 NCL chromatic static contrast anchor (max(|dCb|,|dCr|) >= 0.035
//        and R'G'B' contrast >= 0.10), isolating saturated low-luma HUD icons from luma-only edges.
static inline uint staticContrastAnchorKind(
    texture2d<half, access::sample> lowA,
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowB,
    texture2d<half, access::sample> lowBChroma,
    float2 uv,
    float2 lowStep,
    bool chromaStaticAnchor = false
) {
    half cA = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
    half cB = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
    if (abs(cA - cB) >= half(0.015)) return 0u;
    half centerY = (cA + cB) * half(0.5);
    bool centerChromaStatic = false;
    half2 centerC = half2(half(0.5));
    if (chromaStaticAnchor) {
        half2 cCA = lowAChroma.sample(linearSampler, uv).rg;
        half2 cCB = lowBChroma.sample(linearSampler, uv).rg;
        half2 dCC = abs(cCA - cCB) * half(255.0 / 224.0);
        centerC = (cCA + cCB) * half(0.5);
        half2 cSat = abs(centerC - half2(half(128.0 / 255.0))) * half(255.0 / 224.0);
        centerChromaStatic = max(dCC.x, dCC.y) < half(0.018) && max(cSat.x, cSat.y) >= half(0.045);
    }
    const float2 dirs[4] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f)
    };
    const float dists[7] = { 1.0f, 2.5f, 4.5f, 6.5f, 8.5f, 10.5f, 12.5f };
    bool alive[4] = { false, false, false, false };
    half prevY[4] = { centerY, centerY, centerY, centerY };
    half2 prevC[4] = { centerC, centerC, centerC, centerC };
    int adjStatic = 0;
    bool hitLuma = false;
    bool hitChroma = false;
    for (int d = 0; d < 4; ++d) {
        float2 p = uv + dirs[d] * lowStep;
        half ya = saturate(nv12Luma(lowA.sample(linearSampler, p).r));
        half yb = saturate(nv12Luma(lowB.sample(linearSampler, p).r));
        if (abs(ya - yb) < half(0.015)) {
            half sm = (ya + yb) * half(0.5);
            alive[d] = true;
            prevY[d] = sm;
            adjStatic += 1;
            if (abs(sm - centerY) >= half(0.10)) {
                hitLuma = true;
            }
            if (chromaStaticAnchor && centerChromaStatic) {
                half2 ca = lowAChroma.sample(linearSampler, p).rg;
                half2 cb = lowBChroma.sample(linearSampler, p).rg;
                half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                if (max(dcp.x, dcp.y) < half(0.018)) {
                    half2 scm = (ca + cb) * half(0.5);
                    prevC[d] = scm;
                    half2 dC = (scm - centerC) * half(255.0 / 224.0);
                    if (max(abs(dC.x), abs(dC.y)) >= half(0.035)
                        && bt2100RGBContrast(sm - centerY, dC) >= half(0.10)) {
                        hitChroma = true;
                    }
                }
            }
        } else {
            float2 pb = uv + dirs[d] * (0.5f * lowStep);
            half ba = saturate(nv12Luma(lowA.sample(linearSampler, pb).r));
            half bb = saturate(nv12Luma(lowB.sample(linearSampler, pb).r));
            if (abs(ba - bb) < half(0.015)) {
                half bsm = (ba + bb) * half(0.5);
                if (abs(bsm - centerY) >= half(0.10)) {
                    hitLuma = true;
                }
                if (chromaStaticAnchor && centerChromaStatic) {
                    half2 ca = lowAChroma.sample(linearSampler, pb).rg;
                    half2 cb = lowBChroma.sample(linearSampler, pb).rg;
                    half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                    if (max(dcp.x, dcp.y) < half(0.018)) {
                        half2 bcm = (ca + cb) * half(0.5);
                        half2 dC = (bcm - centerC) * half(255.0 / 224.0);
                        if (max(abs(dC.x), abs(dC.y)) >= half(0.035)
                            && bt2100RGBContrast(bsm - centerY, dC) >= half(0.10)) {
                            hitChroma = true;
                        }
                    }
                }
            }
        }
    }
    if (adjStatic < 2) return 0u;
    if (hitChroma) return 2u;
    if (hitLuma) return 1u;
    for (int s = 1; s < 7; ++s) {
        bool anyAlive = false;
        bool stepHitLuma = false;
        float dist = dists[s];
        for (int d = 0; d < 4; ++d) {
            if (!alive[d]) continue;
            float2 p = uv + dirs[d] * (dist * lowStep);
            half ya = saturate(nv12Luma(lowA.sample(linearSampler, p).r));
            half yb = saturate(nv12Luma(lowB.sample(linearSampler, p).r));
            if (abs(ya - yb) < half(0.015)) {
                half sm = (ya + yb) * half(0.5);
                bool lumaHit = abs(sm - centerY) >= half(0.10) && abs(sm - prevY[d]) >= half(0.05);
                if (lumaHit) {
                    if (!(chromaStaticAnchor && centerChromaStatic)) return 1u;
                    stepHitLuma = true;
                }
                if (chromaStaticAnchor && centerChromaStatic) {
                    half2 ca = lowAChroma.sample(linearSampler, p).rg;
                    half2 cb = lowBChroma.sample(linearSampler, p).rg;
                    half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                    if (max(dcp.x, dcp.y) < half(0.018)) {
                        half2 scm = (ca + cb) * half(0.5);
                        half2 dC = (scm - centerC) * half(255.0 / 224.0);
                        half2 sC = (scm - prevC[d]) * half(255.0 / 224.0);
                        if (max(abs(dC.x), abs(dC.y)) >= half(0.035)
                            && bt2100RGBContrast(sm - centerY, dC) >= half(0.10)
                            && bt2100RGBContrast(sm - prevY[d], sC) >= half(0.05)) {
                            return 2u;
                        }
                        prevC[d] = scm;
                    }
                }
                prevY[d] = sm;
                anyAlive = true;
            } else {
                alive[d] = false;
                float2 pb = uv + dirs[d] * ((dist - 1.0f) * lowStep);
                half ba = saturate(nv12Luma(lowA.sample(linearSampler, pb).r));
                half bb = saturate(nv12Luma(lowB.sample(linearSampler, pb).r));
                if (abs(ba - bb) < half(0.015)) {
                    half bsm = (ba + bb) * half(0.5);
                    bool lumaHit = abs(bsm - centerY) >= half(0.10) && abs(bsm - prevY[d]) >= half(0.05);
                    if (lumaHit) {
                        if (!(chromaStaticAnchor && centerChromaStatic)) return 1u;
                        stepHitLuma = true;
                    }
                    if (chromaStaticAnchor && centerChromaStatic) {
                        half2 ca = lowAChroma.sample(linearSampler, pb).rg;
                        half2 cb = lowBChroma.sample(linearSampler, pb).rg;
                        half2 dcp = abs(ca - cb) * half(255.0 / 224.0);
                        if (max(dcp.x, dcp.y) < half(0.018)) {
                            half2 bcm = (ca + cb) * half(0.5);
                            half2 dC = (bcm - centerC) * half(255.0 / 224.0);
                            half2 sC = (bcm - prevC[d]) * half(255.0 / 224.0);
                            if (max(abs(dC.x), abs(dC.y)) >= half(0.035)
                                && bt2100RGBContrast(bsm - centerY, dC) >= half(0.10)
                                && bt2100RGBContrast(bsm - prevY[d], sC) >= half(0.05)) {
                                return 2u;
                            }
                        }
                    }
                }
            }
        }
        if (stepHitLuma) return 1u;
        if (!anyAlive) break;
    }
    // Isotropic 8-directional diagonal fallback (Kong & Rosenfeld, CVGIP 1989): only runs when >= 2
    // cardinal rays terminated on a moving boundary (curved/circular HUD icon diagonal quadrants).
    // Flat slabs and straight edges (deadCardinals <= 1) exit immediately with zero extra fetches.
    int deadCardinals = (alive[0] ? 0 : 1) + (alive[1] ? 0 : 1) + (alive[2] ? 0 : 1) + (alive[3] ? 0 : 1);
    if (deadCardinals < 2) return 0u;
    const float2 diagDirs[4] = {
        float2(0.70710678f, 0.70710678f), float2(-0.70710678f, 0.70710678f),
        float2(0.70710678f, -0.70710678f), float2(-0.70710678f, -0.70710678f)
    };
    const float diagDists[5] = { 1.5f, 3.5f, 5.5f, 8.0f, 10.5f };
    bool dAlive[4] = { true, true, true, true };
    half dPrevY[4] = { centerY, centerY, centerY, centerY };
    for (int s = 0; s < 5; ++s) {
        bool dAnyAlive = false;
        float dist = diagDists[s];
        for (int d = 0; d < 4; ++d) {
            if (!dAlive[d]) continue;
            float2 p = uv + diagDirs[d] * (dist * lowStep);
            half ya = saturate(nv12Luma(lowA.sample(linearSampler, p).r));
            half yb = saturate(nv12Luma(lowB.sample(linearSampler, p).r));
            if (abs(ya - yb) < half(0.015)) {
                half sm = (ya + yb) * half(0.5);
                if (abs(sm - centerY) >= half(0.10) && (s == 0 || abs(sm - dPrevY[d]) >= half(0.05))) {
                    return 1u;
                }
                dPrevY[d] = sm;
                dAnyAlive = true;
            } else {
                dAlive[d] = false;
            }
        }
        if (!dAnyAlive) break;
    }
    return 0u;
}
static inline bool hasStaticContrastAnchor(
    texture2d<half, access::sample> lowA,
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowB,
    texture2d<half, access::sample> lowBChroma,
    float2 uv,
    float2 lowStep,
    bool chromaStaticAnchor = false
) {
    return staticContrastAnchorKind(lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, chromaStaticAnchor) != 0u;
}
// Requires at least two +/-2 px cardinal neighbors to also agree between native frames A and B,
// collapsing isolated 1-2 px moving zero-crossing filaments while keeping fixed HUD strokes intact.
static inline half nativeStaticNeighborGateNV12(
    texture2d<half, access::sample> a,
    texture2d<half, access::sample> b,
    float2 uv,
    float2 step2
) {
    half dN = abs(a.sample(linearSampler, uv + float2(0.0f, -step2.y)).r
                - b.sample(linearSampler, uv + float2(0.0f, -step2.y)).r) * half(255.0 / 219.0);
    half dS = abs(a.sample(linearSampler, uv + float2(0.0f,  step2.y)).r
                - b.sample(linearSampler, uv + float2(0.0f,  step2.y)).r) * half(255.0 / 219.0);
    half dE = abs(a.sample(linearSampler, uv + float2( step2.x, 0.0f)).r
                - b.sample(linearSampler, uv + float2( step2.x, 0.0f)).r) * half(255.0 / 219.0);
    half dW = abs(a.sample(linearSampler, uv + float2(-step2.x, 0.0f)).r
                - b.sample(linearSampler, uv + float2(-step2.x, 0.0f)).r) * half(255.0 / 219.0);
    half lo1 = min(dN, dS), hi1 = max(dN, dS);
    half lo2 = min(dE, dW), hi2 = max(dE, dW);
    half secondMin = min(max(lo1, lo2), min(hi1, hi2));
    return reverseSmoothstep(half(0.026), half(0.012), secondMin);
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
static inline half rescueChromaDistance(half2 a, half2 b) {
    half2 d = abs(a - b);
    return max(d.x, d.y) * half(255.0 / 224.0);
}
// A nearby continuation of a candidate color may be a large surface behind
// a small foreground detail. Measure in normalized video-range chroma.
static inline half surfaceChromaGap(half2 color, thread const half2 *neighbors) {
    half gap = half(1.0);
    for (int i = 0; i < 4; ++i) {
        gap = min(gap, rescueChromaDistance(color, neighbors[i]));
    }
    return gap;
}
// Evaluates direct 5-point cross patch agreement between lowA(uv + t*dUV) and lowB(uv - (1-t)*dUV)
// in normalized YCbCr space (BMBC ECCV 2020) without relying on degraded lowMid, also returning
// midpoint bilateral chroma at zero extra texture fetches.
static inline bool bilateralPatchEvalChroma(
    texture2d<half, access::sample> lowA,
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowB,
    texture2d<half, access::sample> lowBChroma,
    float2 uv,
    float2 dUV,
    float t,
    float2 lowStep,
    bool motionOOBGuard,
    thread half &outErr,
    thread half &outBiY,
    thread half2 &outBiC,
    thread half &outContrast,
    thread half &outLaplacian
) {
    float2 uvA = uv + t * dUV;
    float2 uvB = uv - (1.0f - t) * dUV;
    if (motionOOBGuard && (!uvInBounds(uvA) || !uvInBounds(uvB))) {
        return false;
    }
    const float2 offs[5] = {
        float2(0.0f, 0.0f),
        float2( lowStep.x, 0.0f), float2(-lowStep.x, 0.0f),
        float2(0.0f,  lowStep.y), float2(0.0f, -lowStep.y)
    };
    half sumY = half(0.0);
    half sumNbrY = half(0.0);
    half minY = half(1.0);
    half maxY = half(0.0);
    half centerBiY = half(0.0);
    for (int i = 0; i < 5; ++i) {
        half ya = saturate(nv12Luma(lowA.sample(linearSampler, uvA + offs[i]).r));
        half yb = saturate(nv12Luma(lowB.sample(linearSampler, uvB + offs[i]).r));
        sumY += abs(ya - yb);
        half ym = half(0.5) * (ya + yb);
        if (i == 0) { centerBiY = ym; } else { sumNbrY += ym; }
        minY = min(minY, ym);
        maxY = max(maxY, ym);
    }
    half2 cA = lowAChroma.sample(linearSampler, uvA).rg;
    half2 cB = lowBChroma.sample(linearSampler, uvB).rg;
    half2 dC = abs(cA - cB) * half(255.0 / 224.0);
    half lumaErr = sumY * half(0.2);
    half chromaErr = max(dC.x, dC.y);
    outErr = max(lumaErr, fma(half(0.72), lumaErr, half(0.35) * chromaErr));
    outBiY = centerBiY;
    outBiC = half(0.5) * (cA + cB);
    outContrast = maxY - minY;
    outLaplacian = abs(fma(half(4.0), centerBiY, -sumNbrY));
    return true;
}
static inline bool bilateralPatchEval(
    texture2d<half, access::sample> lowA,
    texture2d<half, access::sample> lowAChroma,
    texture2d<half, access::sample> lowB,
    texture2d<half, access::sample> lowBChroma,
    float2 uv,
    float2 dUV,
    float t,
    float2 lowStep,
    bool motionOOBGuard,
    thread half &outErr,
    thread half &outBiY,
    thread half &outContrast,
    thread half &outLaplacian
) {
    half2 unusedBiC;
    return bilateralPatchEvalChroma(
        lowA, lowAChroma, lowB, lowBChroma, uv, dUV, t, lowStep, motionOOBGuard,
        outErr, outBiY, unusedBiC, outContrast, outLaplacian);
}
// Single-iteration Tikhonov-damped Symmetric Bilateral Lucas-Kanade step (Bouguet 2001 §2.2-2.3,
// Baker & Matthews IJCV 2004, Bruhn-Weickert-Schnorr IJCV 2005, Park et al. ECCV 2020 BMBC).
// Mirror of previewLKStep in PreviewShaders.metal for bit-exact precomputeMotionDetail parity.
static inline bool lkStep(
    texture2d<half, access::sample> texA,
    texture2d<half, access::sample> texB,
    float2 uv,
    float2 motionScaleXY,
    float t,
    bool motionOOBGuard,
    float maxStepTexels,
    thread float2 &rv
) {
    float2 rDUV = rv * motionScaleXY;
    float2 rUVA = uv + t * rDUV;
    float2 rUVB = uv - (1.0f - t) * rDUV;
    if (motionOOBGuard && (!uvInBounds(rUVA) || !uvInBounds(rUVB))) {
        return false;
    }
    float2 stepUV = 1.0f / float2(texA.get_width(), texA.get_height());
    float aG[9], bG[9];
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 o = float2(float(dx), float(dy)) * stepUV;
            int idx = (dy + 1) * 3 + (dx + 1);
            aG[idx] = float(saturate(nv12Luma(texA.sample(linearSampler, rUVA + o).r)));
            bG[idx] = float(saturate(nv12Luma(texB.sample(linearSampler, rUVB + o).r)));
        }
    }
    float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f, bx = 0.0f, by = 0.0f;
    {
        float r = aG[4] - bG[4];
        float gx = t * 0.5f * (aG[5] - aG[3]) + (1.0f - t) * 0.5f * (bG[5] - bG[3]);
        float gy = t * 0.5f * (aG[7] - aG[1]) + (1.0f - t) * 0.5f * (bG[7] - bG[1]);
        gxx += 2.0f * gx * gx;
        gxy += 2.0f * gx * gy;
        gyy += 2.0f * gy * gy;
        bx += 2.0f * gx * r;
        by += 2.0f * gy * r;
    }
    for (int cy = 0; cy < 2; ++cy) {
        for (int cx = 0; cx < 2; ++cx) {
            int i00 = cy * 3 + cx;
            int i10 = i00 + 1;
            int i01 = i00 + 3;
            int i11 = i01 + 1;
            float r = 0.25f * ((aG[i00] + aG[i10] + aG[i01] + aG[i11])
                             - (bG[i00] + bG[i10] + bG[i01] + bG[i11]));
            float gax = 0.5f * ((aG[i10] - aG[i00]) + (aG[i11] - aG[i01]));
            float gay = 0.5f * ((aG[i01] - aG[i00]) + (aG[i11] - aG[i10]));
            float gbx = 0.5f * ((bG[i10] - bG[i00]) + (bG[i11] - bG[i01]));
            float gby = 0.5f * ((bG[i01] - bG[i00]) + (bG[i11] - bG[i10]));
            float gx = t * gax + (1.0f - t) * gbx;
            float gy = t * gay + (1.0f - t) * gby;
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;
            bx += gx * r;
            by += gy * r;
        }
    }
    const float lambda = 0.0025f;
    float a11 = gxx + lambda;
    float a22 = gyy + lambda;
    float det = a11 * a22 - gxy * gxy;
    if (det < 1e-8f) return true;
    float2 dvTex = float2(-(a22 * bx - gxy * by), -(a11 * by - gxy * bx)) / det;
    float dvLen = length(dvTex);
    if (((as_type<uint>(dvLen) & 0x7F800000u) == 0x7F800000u) || dvLen < 0.04f) return true;
    if (dvLen > maxStepTexels) dvTex *= (maxStepTexels / dvLen);
    rv += dvTex * (stepUV / max(motionScaleXY, float2(1e-7f)));
    return true;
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
        uint kind = staticContrastAnchorKind(lowA, lowAChroma, lowB, lowBChroma, uv, lowStep, anchorChromaContrast);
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
    uint w = detailOut.get_width(), h = detailOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 lowSize = float2(lowA.get_width(), lowA.get_height());
    float2 lowStep = 1.0f / lowSize;
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    uint motionFlags = selectUseSpec ? selectSpecFlags : uint(motionScale.w + 0.5f);
    uint hdrMode = motionFlags & 3u;
    bool hudDehalo = (motionFlags & 8u) != 0u;
    bool safeFinite = (motionFlags & 16u) != 0u;
    bool strictFB = (motionFlags & 32u) != 0u;
    bool mvGridAlign = (motionFlags & 64u) != 0u;
    bool motionOOBGuard = (motionFlags & 256u) != 0u;
    bool staticContourGuard = (motionFlags & 512u) != 0u;
    bool bilateralFlowRescue = (motionFlags & 1024u) != 0u;
    bool subpixelMVRefine = (motionFlags & 2048u) != 0u;
    bool hd1080SharpnessRescue = (motionFlags & 4096u) != 0u;
    bool chromaStaticAnchor = (motionFlags & 16384u) != 0u;
    bool preVTActive = (motionFlags & 32768u) != 0u;
    bool lowStatic = false;
    if (selectUseSpec ? selectSpecRestoreStatic : (weights.y > 0.5f)) {
        half3 la = lowBlur(lowA, lowAChroma, uv, hdrMode);
        half3 lb = lowBlur(lowB, lowBChroma, uv, hdrMode);
        lowStatic = length(la - lb) < half(0.012);
    }
    float fwdScale = motionScale.z;
    float2 gridSize = float2(motion.get_width(), motion.get_height());
    float2 gridStep = 1.0f / gridSize;
    float2 mvUVScale = float2(1.0f);
    float2 fwdMVUVScale = float2(1.0f);
    if (mvGridAlign) {
        float blockPx = (1.0f / max(motionScale.x * gridSize.x, 1e-6f)) > 8.0f ? 16.0f : 4.0f;
        mvUVScale = clamp(1.0f / (motionScale.xy * gridSize * blockPx), float2(0.5f), float2(1.0f));
        if (hasForwardMotion) {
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
    float2 gridFrac = fract(mvUV * gridSize);
    float sx = gridFrac.x < 0.5f ? -1.0f : 1.0f;
    float sy = gridFrac.y < 0.5f ? -1.0f : 1.0f;
    if (staticContourGuard && lowStatic) {
        float maxLocalMV = centerFinite ? length(centerV) : 0.0f;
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
        half lmY = sampleMid ? lowMid.sample(linearSampler, uv).r : lowMid.read(gid).r;
        half laY = lowA.sample(linearSampler, uv).r;
        half midDiff = abs(lmY - laY) * half(255.0 / 219.0);
        // On actively panning frames (720p fast-pan or Pre-VT panning), require precomputed
        // static-contrast anchor verification on all lowStatic candidates (1 L1 read, skipping
        // 4 neighbor gradient fetches) so smooth low-texture moving clouds/skies (MV=0 aperture
        // problem, midDiff 0.009..0.023 in BT.2100 PQ) never false-lock as blocky static islands.
        bool needsAnchorCheck = (selectUseAnchorMap && (sampleMid || preVTActive))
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
            if (selectUseAnchorMap) {
                uint anchorBits = uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f));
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
        if (selectUseAnchorMap && preVTActive
            && (uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f)) & 0xf0u) != 0u) {
            zOut += half(4.0);
        }
        detailOut.write(half4(half(0.0), half(0.0), zOut, half(0.0)), gid);
        return;
    }
    half2 centerFwdRaw = hasForwardMotion
        ? forwardMotion.sample(nearestSampler, fwdMVUV).rg : half2(half(0.0));
    float2 centerFwdV = hasForwardMotion ? -float2(centerFwdRaw) * fwdScale : float2(0.0f);
    float t = weights.x;
    half m0, m1, m2, m3, m4;
    if (sampleMid) {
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
    int totalCandidates = hasForwardMotion ? 7 : 6;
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
        } else if (hasForwardMotion && i == 4) {
            rawV = centerFwdRaw;
            v = centerFwdV;
        } else {
            int idx = hasForwardMotion ? (i - 1) : i;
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
        half eA = validA ? patchDiff(lowA, uvA, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW) : half(1.0);
        half eB = validB ? patchDiff(lowB, uvB, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW) : half(1.0);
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
            half eA = validA ? patchDiff(lowA, uvA, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW) : half(1.0);
            half eB = validB ? patchDiff(lowB, uvB, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW) : half(1.0);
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
                                half eA1 = patchDiff(lowA, rUVA, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW);
                                half eB1 = patchDiff(lowB, rUVB, lowStep, m0, m1, m2, m3, m4, wg1, wg2, wg3, wg4, invW);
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
        if (selectUseAnchorMap) {
            bool nearAnchor = false;
            const int2 nearHUDPx[8] = {
                int2(-8, 0), int2(8, 0), int2(0, -8), int2(0, 8),
                int2(-16, 0), int2(16, 0), int2(0, -16), int2(0, 16)
            };
            for (int g = 0; g < 8; ++g) {
                int2 p = int2(gid) + nearHUDPx[g];
                if (motionOOBGuard && (p.x < 0 || p.x >= int(w) || p.y < 0 || p.y >= int(h))) continue;
                uint2 cp = uint2(clamp(p, int2(0), int2(int(w) - 1, int(h) - 1)));
                if ((uint(fma(float(anchorMap.read(cp).r), 255.0f, 0.5f)) & 2u) != 0u) {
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
            bool nearStaticHUD = selectUseAnchorMap;
            if (!selectUseAnchorMap) {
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
                        half2 rawAtA = hasForwardMotion
                            ? forwardMotion.sample(nearestSampler, bgUVA * fwdMVUVScale).rg
                            : motion.sample(nearestSampler, bgUVA * mvUVScale).rg;
                        float2 vAtA = hasForwardMotion ? -float2(rawAtA) * fwdScale : float2(rawAtA);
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
    if (!hudDisoccluded && hasForwardMotion && (wA + wB > half(0.02))) {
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
    if (!sampleMid && hd1080SharpnessRescue && !hudDisoccluded && !lowStatic && !strictFBFailed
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
                } else if (hasForwardMotion) {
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
                                if (selectUseAnchorMap) {
                                    onStaticHUDStroke = (uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f)) & 1u) != 0u;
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
    } else if (sampleMid && bilateralFlowRescue && !hudDisoccluded) {
        float motionWidth = 1.0f / max(motionScale.x, 1e-6f);
        float scaleFactor = motionWidth / 1920.0f;
        float maxRescueMag = 36.0f * scaleFactor;
        float fastCenterThresh = 48.0f * scaleFactor;
        float minFastCenterMag = 7.5f * scaleFactor;
        float centerMag = centerFinite ? length(centerV) : 0.0f;
        half midY = saturate(nv12Luma(m0));
        bool useChroma = hybridChromaticRescueActive;
        half2 midC = half2(0.0h);
        if (useChroma) {
            // Keep the baseline search on darkening or contradictory matches.
            // If the center vector belongs to a fast background, test overlap in place.
            float2 delta = centerFinite && centerMag <= maxRescueMag ? centerV * motionScale.xy : float2(0.0f);
            float2 a = uv + t * delta, b = uv - (1.0f - t) * delta;
            half ya = saturate(nv12Luma(lowA.sample(linearSampler, a).r));
            half yb = saturate(nv12Luma(lowB.sample(linearSampler, b).r));
            half loss = min(ya, yb) - midY;
            useChroma = loss > half(0.0);
            if (useChroma) {
                midC = lowMidChroma.sample(linearSampler, uv).rg;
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
        if (lowStatic && (useChroma || (centerFinite && centerMag >= 1.5f * scaleFactor && centerMag <= maxRescueMag))) {
            half la0 = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
            half2 ca0 = lowAChroma.sample(linearSampler, uv).rg;
            half cCollapse = max(abs(ca0.x - midC.x), abs(ca0.y - midC.y)) * half(255.0 / 224.0);
            half aSat = max(abs(ca0.x - half(128.0 / 255.0)), abs(ca0.y - half(128.0 / 255.0))) * half(255.0 / 224.0);
            bool lumaCollapsed = (centerFinite && centerMag >= 1.5f * scaleFactor && centerMag <= maxRescueMag)
                && (abs(la0 - midY) >= half(0.06));
            bool chromaCollapsed = (aSat >= half(0.032))
                && ((cCollapse >= half(0.026)) || (abs(la0 - midY) >= half(0.07)));
            allowStaticSelfOverlap = lumaCollapsed || (useChroma && chromaCollapsed);
        }
        if (!lowStatic || allowStaticSelfOverlap) {
        bool centerFwdFinite = hasForwardMotion && isFiniteMotion(centerFwdRaw, centerFwdV, safeFinite);
        float cfwdMag = centerFwdFinite ? length(centerFwdV) : 0.0f;
        // Decouple finer 1056p backward centerV from coarse 540p forward ME so a fast passing background
        // straddling a 32x32 forward block does not suppress rescue on a genuinely slow foreground icon.
        bool fastBwdCenter = centerMag > fastCenterThresh;
        bool fastCenter = fastBwdCenter || (cfwdMag > fastCenterThresh);
        bool rejectSlow = useChroma ? fastBwdCenter : fastCenter;
        bool relaxStatic = useChroma && allowStaticSelfOverlap;
        float2 localCands[7];
        int localCount = 0;
        bool hasSlowCenter = centerMag < 0.5f;
        const float2 cardOffsets[7] = {
            float2(0.0f, 0.0f),
            float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
            float2(0.0f, -1.0f), float2(0.0f, 1.0f),
            float2(sx, sy), float2(-sx, sy)
        };
        for (int p = 0; p < (useChroma ? 7 : 6); ++p) {
            half2 rV = (p == 0) ? centerRaw : motion.sample(nearestSampler, mvUV + (useChroma ? cardOffsets[p] : probeOffsets[p]) * gridStep).rg;
            float2 fv = (p == 0) ? centerV : float2(rV);
            if (!isFiniteMotion(rV, fv, safeFinite)) continue;
            float m = length(fv);
            if (m < 0.5f || m > maxRescueMag) continue;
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
            if (selectUseAnchorMap) {
                uint aBits = uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f));
                // Persistent HUD (bit 3) always stays locked; transient 1-pair static anchor (bit 0) yields
                // only when a slow-moving self-overlapping icon collapsed in vtMid (allowStaticSelfOverlap).
                onStaticHUDStroke = (useChroma && (aBits & 8u) != 0u) || (((aBits & 1u) != 0u) && !relaxStatic);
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
            // Only a flat, colored fill justifies overriding a matching static patch.
            bool keepStatic = relaxStatic
                ? (statCon >= half(0.014) || rescueChromaDistance(statBiC, half2(128.0h / 255.0h)) < half(0.030))
                : hasSlowCenter;
            bool strictlyStatic = onStaticHUDStroke || (statErr < half(0.012) && keepStatic);
            if (!strictlyStatic) {
                half statMidErr = abs(statBiY - midY);
                if (useChroma) statMidErr = max(statMidErr,
                    max(abs(statBiC.x - midC.x), abs(statBiC.y - midC.y)) * half(255.0 / 224.0));
                // Share the four taps across coarse search, refinement and blending.
                half2 neighbors[4];
                if (useChroma) {
                    float2 r = 20.0f * lowStep;
                    neighbors[0] = lowMidChroma.sample(linearSampler, uv + float2(r.x, 0.0f)).rg;
                    neighbors[1] = lowMidChroma.sample(linearSampler, uv - float2(r.x, 0.0f)).rg;
                    neighbors[2] = lowMidChroma.sample(linearSampler, uv + float2(0.0f, r.y)).rg;
                    neighbors[3] = lowMidChroma.sample(linearSampler, uv - float2(0.0f, r.y)).rg;
                }
                half2 bestBiC = midC;
                half bestBiScore = half(1e4);
                half bestBiErr = half(1.0);
                half bestBiCon = half(0.0);
                half bestBiLap = half(0.0);
                half bestBiMidErr = half(0.0);
                half bestBiMidChromaErr = half(0.0);
                half bestBiSat = half(0.0);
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
                    half2 rawB = motion.sample(nearestSampler, uvB * mvUVScale).rg;
                    float2 vAtB = float2(rawB);
                    float consistencyTol = max(5.0f * scaleFactor, 0.35f * m);
                    if (!isFiniteMotion(rawB, vAtB, safeFinite)
                        || length(vAtB - fv) > consistencyTol) {
                        continue;
                    }
                    // Global forward-backward consistency (Sundaram ECCV 2010 / Meister AAAI 2018):
                    // rejects contradictory occlusion macroblocks even against flat untextured skies.
                    if (centerFwdFinite && cfwdMag <= fastCenterThresh) {
                        float fbCenterTol = max(6.0f * scaleFactor, 0.45f * m);
                        if (length(fv - centerFwdV) > fbCenterTol) {
                            float2 uvA = uv + t * dUV;
                            if (motionOOBGuard && !uvInBounds(uvA)) continue;
                            half2 rawFA = forwardMotion.sample(nearestSampler, uvA * fwdMVUVScale).rg;
                            float2 vFA = -float2(rawFA) * fwdScale;
                            float fbATol = max(5.0f * scaleFactor, 0.35f * m);
                            if (!isFiniteMotion(rawFA, vFA, safeFinite)
                                || length(vFA) > fastCenterThresh
                                || length(fv - vFA) > fbATol) {
                                continue;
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
                    if (useChroma && biY <= midY) continue;
                    half biMidYErr = abs(biY - midY);
                    half biMidCErr = max(abs(biC.x - midC.x), abs(biC.y - midC.y)) * half(255.0 / 224.0);
                    half biSat = max(abs(biC.x - half(128.0 / 255.0)), abs(biC.y - half(128.0 / 255.0)))
                        * half(255.0 / 224.0);
                    bool strongChromaCollapse = useChroma && (biSat >= half(0.032)) && (pErr < half(0.012))
                        && ((biMidCErr >= half(0.024)) || (biMidYErr >= half(0.070)))
                        && surfaceChromaGap(biC, neighbors) >= half(0.030);
                    if (fastCenter && pCon < half(0.18) && !strongChromaCollapse) continue;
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
                    bool preferStatic = useChroma ? statMidErr < half(0.055)
                        : !(biMidYErr + half(0.06) < statMidErr);
                    if (preferStatic && statErr < half(0.015) && statErr < pErr + half(0.005)) {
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
                            if (tm < 0.25f * scaleFactor || tm > maxRescueMag) continue;
                            if (rejectSlow && tm < minFastCenterMag) continue;
                            float2 dUV = tv * motionScale.xy;
                            half pErr = half(1.0), biY = half(0.0), pCon = half(0.0), pLap = half(0.0);
                            half2 biC = midC;
                            if (!bilateralPatchEvalChroma(
                                lowA, lowAChroma, lowB, lowBChroma, uv, dUV, t, lowStep, motionOOBGuard,
                                pErr, biY, biC, pCon, pLap)) {
                                continue;
                            }
                            if (useChroma && biY <= midY) continue;
                            half biMidYErr = abs(biY - midY);
                            half biMidCErr = max(abs(biC.x - midC.x), abs(biC.y - midC.y)) * half(255.0 / 224.0);
                            half biSat = max(abs(biC.x - half(128.0 / 255.0)), abs(biC.y - half(128.0 / 255.0)))
                                * half(255.0 / 224.0);
                            bool strongC = useChroma && (biSat >= half(0.032)) && (pErr < half(0.012))
                                && ((biMidCErr >= half(0.024)) || (biMidYErr >= half(0.070)))
                                && surfaceChromaGap(biC, neighbors) >= half(0.030);
                            if (fastCenter && pCon < half(0.18) && !strongC) continue;
                            bool preferStatic = useChroma ? statMidErr < half(0.055)
                                : !(biMidYErr + half(0.06) < statMidErr);
                            if (preferStatic && statErr < half(0.015) && statErr < pErr + half(0.005)) {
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
                    half chromaTrig = max(
                        smoothstep(half(0.022), half(0.044), bestBiMidChromaErr),
                        smoothstep(half(0.065), half(0.125), bestBiMidErr));
                    half wChroma = chromaTrig
                        * smoothstep(half(0.030), half(0.044), bestBiSat)
                        * reverseSmoothstep(half(0.014), half(0.005), bestBiErr);
                    if (useChroma) {
                        wChroma *= smoothstep(half(0.018), half(0.036), surfaceChromaGap(bestBiC, neighbors));
                    }
                    half wCollapse = max(max(wLap, wCon), useChroma ? max(wInt, wChroma) : wInt);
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
    if (selectUseAnchorMap && preVTActive) {
        if ((uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f)) & 0xf0u) != 0u) {
            packedZ += half(4.0);
        }
    }
    detailOut.write(
        half4(half(clampedDUV.x), half(clampedDUV.y), packedZ, packedW),
        gid);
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
    bool hudDehalo = (qualityFlags & 4u) != 0u;
    bool iconEnvelope = (qualityFlags & 16u) != 0u;
    bool adaptiveCAS = (qualityFlags & 32u) != 0u;
    bool identityLow = (qualityFlags & 64u) != 0u;
    bool motionOOBGuard = (qualityFlags & 256u) != 0u;
    bool shaderGatherOpt = (qualityFlags & 512u) != 0u;
    bool staticContourGuard = (qualityFlags & 1024u) != 0u;
    bool haloSuppress = (qualityFlags & 2048u) != 0u;
    bool bilateralFlowRescue = (qualityFlags & 4096u) != 0u;
    bool vtBorderGuard = (qualityFlags & 8192u) != 0u;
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
            if (!(shaderGatherOpt && identityLow && nv12) || singleSidedHUD) {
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
                bool rejectUncontaminatedDisocc = false;
                bool verifiedHUDDisocc = false;
                if (singleSidedHUD) {
                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                    half2 curAUV = lowAChroma.sample(linearSampler, uv).rg;
                    half2 curBUV = lowBChroma.sample(linearSampler, uv).rg;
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
                            half2 baseBUV = lowBChroma.sample(linearSampler, uvB).rg;
                            half hudY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                            half2 hudUV = lowAChroma.sample(linearSampler, uvA).rg;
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
                            half2 baseAUV = lowAChroma.sample(linearSampler, uvA).rg;
                            half hudY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                            half2 hudUV = lowBChroma.sample(linearSampler, uvB).rg;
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
                    if (singleSideBilateral < half(0.999)) {
                        half3 singleBase = wb > wa ? baseB : baseA;
                        half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), length(midpoint - singleBase));
                        detailGain = mix(singleAgree, half(1.0), singleSideBilateral);
                    }
                    half3 envMin = min(midpoint, min(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
                    half3 envMax = max(midpoint, max(wA > half(0.1) ? srcA : midpoint, wB > half(0.1) ? srcB : midpoint));
                    color = clamp(baseColor + conf * detailGain * detail, envMin, envMax);
                    if (bilateralFlowRescue && bilateralRescue && wA > half(0.02) && wB > half(0.02)) {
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
            half haloW = (half(1.0) - smoothstep(half(0.05), half(0.35), motionConf))
                * smoothstep(half(0.045), half(0.14), frameDiff)
                * smoothstep(half(0.025), half(0.075), midEscape);
            casGain *= (half(1.0) - half(0.88) * haloW);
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
    bool bt2020 = hdrMode >= 1u;
    bool hudDehalo = (qualityFlags & 4u) != 0u;
    bool iconEnvelope = (qualityFlags & 16u) != 0u;
    bool adaptiveCAS = (qualityFlags & 32u) != 0u;
    bool identityLow = (qualityFlags & 64u) != 0u;
    bool motionOOBGuard = (qualityFlags & 256u) != 0u;
    bool shaderGatherOpt = (qualityFlags & 512u) != 0u;
    bool staticContourGuard = (qualityFlags & 1024u) != 0u;
    bool haloSuppress = (qualityFlags & 2048u) != 0u;
    bool bilateralFlowRescue = (qualityFlags & 4096u) != 0u;
    bool vtBorderGuard = (qualityFlags & 8192u) != 0u;
    bool chromaStaticAnchor = (qualityFlags & 32768u) != 0u;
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
        ? smoothstep(half(0.25), half(0.80), min(md.z, md.w)) : half(0.0);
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
                        half2 curAUV = lowAChroma.sample(linearSampler, uvCenter).rg;
                        half2 curBUV = lowBChroma.sample(linearSampler, uvCenter).rg;
                        half baseBYC = saturate(nv12Luma(lowB.sample(linearSampler, uvBC).r));
                        half2 baseBUV = identityLow ? srcBUV : lowBChroma.sample(linearSampler, uvBC).rg;
                        half hudYC = saturate(nv12Luma(lowA.sample(linearSampler, uvAC).r));
                        half2 hudUVC = lowAChroma.sample(linearSampler, uvAC).rg;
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
                        half2 curAUV = lowAChroma.sample(linearSampler, uvCenter).rg;
                        half2 curBUV = lowBChroma.sample(linearSampler, uvCenter).rg;
                        half baseAYC = saturate(nv12Luma(lowA.sample(linearSampler, uvAC).r));
                        half2 baseAUV = identityLow ? srcAUV : lowAChroma.sample(linearSampler, uvAC).rg;
                        half hudYC = saturate(nv12Luma(lowB.sample(linearSampler, uvBC).r));
                        half2 hudUVC = lowBChroma.sample(linearSampler, uvBC).rg;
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
                half2 uvMin = min(midUV, min(wAC > half(0.1) ? srcAUV : midUV, wBC > half(0.1) ? srcBUV : midUV));
                half2 uvMax = max(midUV, max(wAC > half(0.1) ? srcAUV : midUV, wBC > half(0.1) ? srcBUV : midUV));
                outChroma = clamp(baseUVC + confC * chromaBilateral * detailUV, uvMin, uvMax);
                if (bilateralFlowRescue && bilateralRescue && wAC > half(0.02) && wBC > half(0.02)) {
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
                        ? smoothstep(half(0.25), half(0.80), min(pwA, pwB)) : half(0.0);
                    bool needsA = !(shaderGatherOpt && identityLow)
                        || (hudDehalo && pwA > half(0.70) && pwB < half(0.05))
                        || pixelPairedConf > half(0.0);
                    bool needsB = !(shaderGatherOpt && identityLow)
                        || (hudDehalo && pwB > half(0.70) && pwA < half(0.05))
                        || pixelPairedConf > half(0.0);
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
                    bool rejectUncontaminatedY = false;
                    bool verifiedHUDY = false;
                    if (hudDehalo) {
                        if (pwB > half(0.70) && pwA < half(0.05)) {
                            half haloGate = half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseBY));
                            half pull = pwB * haloGate * half(0.45);
                            if (staticContourGuard && (!motionOOBGuard || uvInBounds(uvA))) {
                                half occA = abs(lowA.sample(linearSampler, uvA).r - lowB.sample(linearSampler, uvA).r)
                                    * half(255.0 / 219.0);
                                if (occA < (hudDisocc ? half(0.016) : half(0.028))) {
                                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                                    half2 curAUV = lowAChroma.sample(linearSampler, uv).rg;
                                    half2 curBUV = lowBChroma.sample(linearSampler, uv).rg;
                                    half2 baseBUV = lowBChroma.sample(linearSampler, uvB).rg;
                                    half hudY = saturate(nv12Luma(lowA.sample(linearSampler, uvA).r));
                                    half2 hudUV = lowAChroma.sample(linearSampler, uvA).rg;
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
                            half haloGate = half(1.0) - smoothstep(half(0.04), half(0.12), abs(midY - baseAY));
                            half pull = pwA * haloGate * half(0.45);
                            if (staticContourGuard && (!motionOOBGuard || uvInBounds(uvB))) {
                                half occB = abs(lowA.sample(linearSampler, uvB).r - lowB.sample(linearSampler, uvB).r)
                                    * half(255.0 / 219.0);
                                if (occB < (hudDisocc ? half(0.016) : half(0.028))) {
                                    half curAY = saturate(nv12Luma(lowA.sample(linearSampler, uv).r));
                                    half curBY = saturate(nv12Luma(lowB.sample(linearSampler, uv).r));
                                    half2 curAUV = lowAChroma.sample(linearSampler, uv).rg;
                                    half2 curBUV = lowBChroma.sample(linearSampler, uv).rg;
                                    half2 baseAUV = lowAChroma.sample(linearSampler, uvA).rg;
                                    half hudY = saturate(nv12Luma(lowB.sample(linearSampler, uvB).r));
                                    half2 hudUV = lowBChroma.sample(linearSampler, uvB).rg;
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
                        if (haloSuppress && !verifiedHUDY && min(pwA, pwB) < half(0.25)) {
                            half bilateralW = smoothstep(half(0.05), half(0.25), min(pwA, pwB));
                            half singleBaseY = pwb > pwa ? baseBY : baseAY;
                            half singleAgree = half(1.0) - smoothstep(half(0.04), half(0.10), abs(midY - singleBaseY));
                            lumaDetailGain = mix(singleAgree, half(1.0), bilateralW);
                        }
                        half envMinY = min(midY, min(pwA > half(0.1) ? srcAY : midY, pwB > half(0.1) ? srcBY : midY));
                        half envMaxY = max(midY, max(pwA > half(0.1) ? srcAY : midY, pwB > half(0.1) ? srcBY : midY));
                        y = clamp(baseY + pConf * lumaDetailGain * detailY, envMinY, envMaxY);
                        if (bilateralFlowRescue && bilateralRescue && pwA > half(0.02) && pwB > half(0.02)) {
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
                    half haloW = (half(1.0) - smoothstep(half(0.05), half(0.35), motionConf))
                        * smoothstep(half(0.045), half(0.14), frameDiff)
                        * smoothstep(half(0.025), half(0.075), midEscape);
                    casGain *= (half(1.0) - half(0.88) * haloW);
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
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    half4 prev = ((sceneMoving & 2u) != 0u) ? half4(0.0) : prevPersist.read(gid);
    uint prevOpq = uint(fma(float(prev.r), 255.0f, 0.5f));
    uint prevEdg = uint(fma(float(prev.g), 255.0f, 0.5f));

    half yA = saturate(nv12Luma(lowA.read(gid).r));
    half yB = saturate(nv12Luma(lowB.read(gid).r));
    half2 cA = lowAChroma.sample(linearSampler, uv).rg;
    half2 cB = lowBChroma.sample(linearSampler, uv).rg;
    half2 dC = abs(cA - cB) * half(255.0 / 224.0);
    uint aBits = uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f));
    uint outOpq = 0u;
    half outRefY = half(0.0);
    // Reference-anchored opaque persistence: lock initial luma refY (.b) at age 1 and reject
    // cumulative drift >= 0.012 across frames so slowly drifting 3D foreground silhouettes cannot
    // random-walk to minAge while bit-exact 2D HUD overlays persist indefinitely.
    if (abs(yA - yB) < half(0.012) && max(dC.x, dC.y) < half(0.016) && (aBits & 2u) != 0u) {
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
    float mA = length(float2(gA));
    float mB = length(float2(gB));
    // Polarity-invariant axial gradient orientation persistence (Dekel et al. CVPR 2017 §3.1;
    // Bigun & Granlund ICCV 1987; Freeman & Adelson TPAMI 1991): for I = a*H + (1-a)*B, the edge
    // term (H - B) * grad(a) reverses sign (cos = -1) and varies widely in magnitude as moving
    // background B(t) sweeps across border luminance H (e.g. shadow <-> sky behind a dark-gray
    // ring), while its unoriented axial normal (|cos| >= 0.88) stays locked to the static HUD contour.
    float cosSim = abs(dot(float2(gA), float2(gB))) / (mA * mB + 1e-6f);
    uint outEdg = 0u;
    half outRefAng = half(0.0);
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
    nextPersist.write(
        half4(half(outOpq) * half(1.0 / 255.0), half(outEdg) * half(1.0 / 255.0), outRefY, outRefAng), gid);
}

// 4x4 max-pool onto a 1/4-resolution tile grid combining:
//  (1) opaque persistent HUD tile density (`opqCount >= 2` at 720p / `>= 3` at 1056p rejects single-pixel
//      tangent noise), and
//  (2) BT.2100 chroma-aware directional static gradients (posX, negX, posY, negY) for the Stroke Width
//      Transform opposing-polarity invariant (Epshtein et al. CVPR 2010 / Wang et al. IEEE ICME 2006),
//      separating bounded 2D HUD graphics from one-sided 3D foreground silhouettes.
kernel void poolPersistOpaque4x(
    texture2d<half, access::sample> persistMap [[texture(0)]],
    texture2d<half, access::read> lowALuma [[texture(1)]],
    texture2d<half, access::sample> lowAChroma [[texture(2)]],
    texture2d<half, access::read> lowBLuma [[texture(3)]],
    texture2d<half, access::sample> lowBChroma [[texture(4)]],
    texture2d<half, access::write> opqZoneOut [[texture(5)]],
    texture2d<half, access::write> gradZoneOut [[texture(6)]],
    constant uint &minAge [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ow = opqZoneOut.get_width(), oh = opqZoneOut.get_height();
    if (gid.x >= ow || gid.y >= oh) return;
    uint lw = lowALuma.get_width(), lh = lowALuma.get_height();
    float2 invL = 1.0f / float2(lw, lh);
    float2 pStep = 1.0f / float2(persistMap.get_width(), persistMap.get_height());
    bool subPersist = lw < persistMap.get_width();
    uint x0 = gid.x * 4u, y0 = gid.y * 4u;

    uint opqCount = 0u;
    half maxPX = half(0.0), maxNX = half(0.0), maxPY = half(0.0), maxNY = half(0.0);
    half sumAbsX = half(0.0), sumAbsY = half(0.0);
    for (uint dy = 0u; dy < 4u; ++dy) {
        uint ny = min(y0 + dy, lh - 1u);
        uint ym = (ny > 0u) ? ny - 1u : 0u;
        uint yp = (ny + 1u < lh) ? ny + 1u : lh - 1u;
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint nx = min(x0 + dx, lw - 1u);
            float2 uv = (float2(nx, ny) + 0.5f) * invL;
            half pVal = persistMap.sample(nearestSampler, uv).r;
            if (subPersist) {
                pVal = max(pVal, persistMap.sample(nearestSampler, uv + float2(0.5f * pStep.x, 0.0f)).r);
                pVal = max(pVal, persistMap.sample(nearestSampler, uv + float2(0.0f, 0.5f * pStep.y)).r);
            }
            uint opq = uint(fma(float(pVal), 255.0f, 0.5f));
            if (opq >= minAge) {
                opqCount += 1u;
            }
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
            // Chroma-aware BT.2100 R/B channel static gradients preserve saturated dark-on-dark
            // chromatic HUD icons (e.g. red wanted stars over dark night sky).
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
    // Dominant-axis structure-tensor suppression (Bigun & Granlund 1987 / Epshtein et al. CVPR 2010):
    // reject tangential raster-staircase gradients on gently curved 3D silhouettes (e.g. cap/helmet dome
    // apex where |gX| < 0.5 |gY|) while preserving orthogonal and 45-degree 2D HUD strokes.
    if (sumAbsX < half(0.5) * sumAbsY) {
        maxPX = half(0.0);
        maxNX = half(0.0);
    }
    if (sumAbsY < half(0.5) * sumAbsX) {
        maxPY = half(0.0);
        maxNY = half(0.0);
    }
    uint minCount = (lw <= 1280u) ? 2u : 3u;
    opqZoneOut.write(half4((opqCount >= minCount) ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
    gradZoneOut.write(saturate(half4(maxPX, maxNX, maxPY, maxNY)), gid);
}

// Opt-in sparse Pre-VT HUD zone front-end (`PLAYGLIDE_PREVT_SPARSE_GRAD=1`), mathematically bit-exact
// with `poolPersistOpaque4x -> dilateGradH1D -> gateOpqSeedsByGradV -> dilateMask1D`:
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
// skip all `maskRaw` reads and eliminate the full-res `maskH` intermediate write+read bit-exact.
kernel void dilateMask2DSparseTG(
    texture2d<half, access::read> srcMask [[texture(0)]],
    texture2d<half, access::read> opqZone [[texture(1)]],
    texture2d<half, access::write> dstMask [[texture(2)]],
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
    dstMask.write(half4(acc != 0u ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

// Separable 1D horizontal max-dilation of directional static gradients (posX, negX, posY, negY).
kernel void dilateGradH1D(
    texture2d<half, access::read> srcGrad [[texture(0)]],
    texture2d<half, access::write> dstGrad [[texture(1)]],
    constant int4 &params [[buffer(0)]], // x=dx, y=dy, z=rGrad
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstGrad.get_width(), h = dstGrad.get_height();
    if (gid.x >= w || gid.y >= h) return;
    int ix = int(gid.x), iy = int(gid.y);
    int r = params.z;
    half4 acc = half4(0.0);
    for (int k = -r; k <= r; ++k) {
        uint2 p = uint2(clamp(ix + k * params.x, 0, int(w) - 1), clamp(iy + k * params.y, 0, int(h) - 1));
        acc = max(acc, srcGrad.read(p));
    }
    dstGrad.write(acc, gid);
}

// Fused vertical gradient dilation + SWT opposing-polarity Canny strong-seed gate (Epshtein et al.
// CVPR 2010 / Canny TPAMI 1986): gates opaque persistent HUD seeds BEFORE hysteresis dilation so
// verified 2D HUD graphics (oppGrad >= 0.045; real HUD 0.151..0.252) expand cleanly to their outer
// translucent rings/borders while one-sided 3D foreground silhouettes (cap/head <= 0.015) yield 0.
kernel void gateOpqSeedsByGradV(
    texture2d<half, access::read> srcGradH [[texture(0)]],
    texture2d<half, access::read> srcOpqRaw [[texture(1)]],
    texture2d<half, access::write> dstOpqSeed [[texture(2)]],
    constant int4 &params [[buffer(0)]], // x=dx, y=dy, z=rGrad
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstOpqSeed.get_width(), h = dstOpqSeed.get_height();
    if (gid.x >= w || gid.y >= h) return;
    if (srcOpqRaw.read(gid).r < half(0.5)) {
        dstOpqSeed.write(half4(half(0.0)), gid);
        return;
    }
    int ix = int(gid.x), iy = int(gid.y);
    int r = params.z;
    half4 acc = half4(0.0);
    for (int k = -r; k <= r; ++k) {
        uint2 p = uint2(clamp(ix + k * params.x, 0, int(w) - 1), clamp(iy + k * params.y, 0, int(h) - 1));
        acc = max(acc, srcGradH.read(p));
    }
    half oppGrad = max(min(acc.x, acc.y), min(acc.z, acc.w));
    dstOpqSeed.write(half4((oppGrad >= half(0.045)) ? half(1.0) : half(0.0), half(0.0), half(0.0), half(0.0)), gid);
}

// Separable 1D binary mask dilation (O(2r) instead of O(r^2)): used both for the 1/4-res Canny hysteresis
// anchor zone (r=2 -> +/-8..12 px) and for Pre-VT HUD outline/ring margin dilation (r=2 720p, r=3 1056p).
kernel void dilateMask1D(
    texture2d<half, access::read> srcMask [[texture(0)]],
    texture2d<half, access::write> dstMask [[texture(1)]],
    constant int4 &params [[buffer(0)]], // x=dx, y=dy, z=radius
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstMask.get_width(), h = dstMask.get_height();
    if (gid.x >= w || gid.y >= h) return;
    int ix = int(gid.x), iy = int(gid.y);
    int r = params.z;
    half acc = half(0.0);
    for (int k = -r; k <= r; ++k) {
        int nx = clamp(ix + k * params.x, 0, int(w) - 1);
        int ny = clamp(iy + k * params.y, 0, int(h) - 1);
        if (srcMask.read(uint2(nx, ny)).r > half(0.5)) {
            acc = half(1.0);
            break;
        }
    }
    dstMask.write(half4(acc, half(0.0), half(0.0), half(0.0)), gid);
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
