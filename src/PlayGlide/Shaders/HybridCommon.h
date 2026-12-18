#pragma once
#include <metal_stdlib>
using namespace metal;
// Shared MSL helpers for HybridShaders.metal and PreviewShaders.metal.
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
        half t = saturate(yPos * half(1.0 / 0.08));
        half yAnchored = yPos * mix(half(0.25), half(1.0), t);
        half2 cBoost = cbcr * mix(half(0.75), half(1.12), t);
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
static inline half reverseSmoothstep(half hi, half lo, half x) {
    return half(1.0) - smoothstep(lo, hi, x);
}
static inline bool uvInBounds(float2 p) {
    return all(p >= 0.0f) && all(p <= 1.0f);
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
// Catmull-Rom from nine bilinear taps with 2x2 neighborhood anti-ringing clamp.
static inline float hybridCatmullRomQuad(
    texture2d<half, access::sample> image, float2 uv, bool antiRing,
    thread half4 &outQuad, thread float2 &outCenter, thread float2 &outFrac, thread float2 &outInvSize
) {
    float2 size = float2(image.get_width(), image.get_height());
    outInvSize = 1.0f / size;
    float2 position = uv * size;
    float2 center = floor(position - 0.5f) + 0.5f;
    float2 f = position - center;
    outCenter = center;
    outFrac = f;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 p0 = (center - 1.0f) * outInvSize, p12 = (center + w2 / w12) * outInvSize, p3 = (center + 2.0f) * outInvSize;
    float result = float(image.sample(linearSampler, float2(p0.x, p0.y)).r) * w0.x * w0.y;
    result += float(image.sample(linearSampler, float2(p12.x, p0.y)).r) * w12.x * w0.y;
    result += float(image.sample(linearSampler, float2(p3.x, p0.y)).r) * w3.x * w0.y;
    result += float(image.sample(linearSampler, float2(p0.x, p12.y)).r) * w0.x * w12.y;
    result += float(image.sample(linearSampler, float2(p12.x, p12.y)).r) * w12.x * w12.y;
    result += float(image.sample(linearSampler, float2(p3.x, p12.y)).r) * w3.x * w12.y;
    result += float(image.sample(linearSampler, float2(p0.x, p3.y)).r) * w0.x * w3.y;
    result += float(image.sample(linearSampler, float2(p12.x, p3.y)).r) * w12.x * w3.y;
    result += float(image.sample(linearSampler, float2(p3.x, p3.y)).r) * w3.x * w3.y;
    outQuad = half4(0.0);
    if (antiRing) {
        half4 g = image.gather(linearSampler, (center + 0.5f) * outInvSize, int2(0), component::x);
        outQuad = g;
        float lo = float(min(min(g.x, g.y), min(g.z, g.w)));
        float hi = float(max(max(g.x, g.y), max(g.z, g.w)));
        result = clamp(result, lo, hi);
    }
    return result;
}
static inline float catmullRom(texture2d<half, access::sample> image, float2 uv, bool antiRing = true) {
    half4 quad;
    float2 center, frac, invSize;
    return hybridCatmullRomQuad(image, uv, antiRing, quad, center, frac, invSize);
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
    return isFiniteHalf2(raw);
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
    float2 step2,
    float4 clampRect = float4(0.0f, 0.0f, 1.0f, 1.0f)
) {
    float2 uN = clamp(uv + float2(0.0f, -step2.y), clampRect.xy, clampRect.zw);
    float2 uS = clamp(uv + float2(0.0f,  step2.y), clampRect.xy, clampRect.zw);
    float2 uE = clamp(uv + float2( step2.x, 0.0f), clampRect.xy, clampRect.zw);
    float2 uW = clamp(uv + float2(-step2.x, 0.0f), clampRect.xy, clampRect.zw);
    half dN = abs(a.sample(linearSampler, uN).r - b.sample(linearSampler, uN).r) * half(255.0 / 219.0);
    half dS = abs(a.sample(linearSampler, uS).r - b.sample(linearSampler, uS).r) * half(255.0 / 219.0);
    half dE = abs(a.sample(linearSampler, uE).r - b.sample(linearSampler, uE).r) * half(255.0 / 219.0);
    half dW = abs(a.sample(linearSampler, uW).r - b.sample(linearSampler, uW).r) * half(255.0 / 219.0);
    half lo1 = min(dN, dS), hi1 = max(dN, dS);
    half lo2 = min(dE, dW), hi2 = max(dE, dW);
    half secondMin = min(max(lo1, lo2), min(hi1, hi2));
    return reverseSmoothstep(half(0.026), half(0.012), secondMin);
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

static inline void sampleMidPatch5(
    texture2d<half, access::sample> lowMid,
    float2 uvMid,
    float2 lowStep,
    thread half &m0, thread half &m1, thread half &m2, thread half &m3, thread half &m4,
    thread half &wg1, thread half &wg2, thread half &wg3, thread half &wg4, thread half &invW
) {
    m0 = lowMid.sample(linearSampler, uvMid).r;
    m1 = lowMid.sample(linearSampler, uvMid + float2(lowStep.x, 0.0f)).r;
    m2 = lowMid.sample(linearSampler, uvMid - float2(lowStep.x, 0.0f)).r;
    m3 = lowMid.sample(linearSampler, uvMid + float2(0.0f, lowStep.y)).r;
    m4 = lowMid.sample(linearSampler, uvMid - float2(0.0f, lowStep.y)).r;
    wg1 = half(1.0) / (half(1.0) + half(16.0) * abs(m1 - m0));
    wg2 = half(1.0) / (half(1.0) + half(16.0) * abs(m2 - m0));
    wg3 = half(1.0) / (half(1.0) + half(16.0) * abs(m3 - m0));
    wg4 = half(1.0) / (half(1.0) + half(16.0) * abs(m4 - m0));
    invW = half(1.0) / (half(1.0) + wg1 + wg2 + wg3 + wg4);
}
