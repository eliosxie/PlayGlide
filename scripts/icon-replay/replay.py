"""Offline 4K NV12 comparison with existing PlayGlide diagnostic captures.

Requires NumPy, OpenCV, macOS 27 with Metal and VideoToolbox, and Xcode.
Run python3 scripts/icon-replay/replay.py parity --base /path/to/old.metal
or choose chroma (full experimental path), slow (local chroma rescue),
fast (motion override), clean (fast with pre-inpainting). Timings only
include select and merge. Difference maps measure change, not accuracy.
"""

import argparse
from pathlib import Path
import subprocess
import tempfile
import cv2
import numpy as np
from motion import frames, components, load, verified

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "src/PlayGlide/Shaders/HybridShaders.metal"
SIZE = np.array([3840, 2160])


def fast_regions(images, features):
    boxes = []
    for i, j in [(0, 1), (1, 0)]:
        for f in features[i]:
            xy = f[:2]
            hit = verified(
                images[i][1], images[j][1], xy, int(np.ceil(max(f[2:4]) / 2)) + 3
            )
            if hit is None or np.linalg.norm(hit[0] - xy) < 60:
                continue
            mid = (xy + hit[0]) / 2
            if any(np.linalg.norm(mid - e[:2] * SIZE) < 5 for e in boxes[::2]):
                continue
            boxes.extend(
                [
                    np.r_[mid / SIZE, (j - i) * (xy - hit[0]) / SIZE],
                    np.r_[(f[2:4] + 2) / SIZE, (f[5:7] + 128) / 255],
                ]
            )
    return boxes


def slow_regions(images, features):
    ya, yb = (im[0] for im in images)
    boxes = []
    for p in features[0]:
        matches = [
            q
            for q in features[1]
            if 4 <= np.linalg.norm(q[:2] - p[:2]) <= 72
            and abs(q[7] - p[7]) <= 6
            and np.max(abs(p[5:7] - q[5:7])) <= 2
            and abs(p[4] / q[4] - 1) < 0.2
            and np.abs(p[8:] - q[8:]).mean() < 0.15
        ]
        if len(matches) != 1:
            continue
        q = matches[0]
        mid = (p[:2] + q[:2]) / 2
        x, j = np.rint(mid).astype(int)
        rect = np.s_[max(j - 80, 0) : j + 80, max(x - 80, 0) : x + 80]
        if np.median(abs(ya[rect].astype(int) - yb[rect])) > 4:
            boxes.append(np.r_[mid / SIZE, 2 * np.maximum(p[2:4], q[2:4]) / SIZE])
    return boxes


def inpaint(path, name, boxes):
    """Remove matched color only when both low-resolution endpoints agree."""
    frames = []
    for side in "AB":
        data = np.fromfile(
            path.with_name(path.name.replace("_prev", "_low" + side)), np.uint8
        )
        frames.append(
            [data[:921600].reshape(720, 1280), data[921600:].reshape(360, 640, 2)]
        )
    safe = []
    for pose, feat in np.asarray(boxes, np.float32).reshape(-1, 2, 4):
        centers = [(pose[:2] + sgn * 0.5 * pose[2:]) * [640, 360] for sgn in [1, -1]]
        masks = []
        for (_, c), (x, j) in zip(frames, centers):
            mask = np.zeros((360, 640), np.uint8)
            w, h = np.ceil(feat[:2] * [640, 360]).astype(int)
            x, j = round(x), round(j)
            mask[max(0, j - h) : j + h + 1, max(0, x - w) : x + w + 1] = 1
            mask[np.linalg.norm(c - feat[2:] * 255, axis=2) > 4] = 0
            masks.append(mask)
        if min(m.sum() for m in masks) < 4:
            continue
        safe.extend([pose, feat])
        for (y, c), m in zip(frames, masks):
            cm = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            ym = cv2.resize(cm, (1280, 720), interpolation=cv2.INTER_NEAREST)
            y[:] = cv2.inpaint(y, ym, 3, cv2.INPAINT_NS)
            for k in [0, 1]:
                c[:, :, k] = cv2.inpaint(c[:, :, k], cm, 2, cv2.INPAINT_NS)
    for side, (y, c) in zip("AB", frames):
        name.with_name(name.name + side + ".nv12").write_bytes(
            y.tobytes() + c.tobytes()
        )
    return safe


def prepare(root, tmp, mode):
    for scene, folder, first in [
        ("road", "overhead-icon-diag-fast", 1),
        ("char", "overhead-icon-diag-fast", 4),
        ("pole", "overhead-icon-diag", 4),
    ]:
        paths = frames(root / folder / "frames", first)
        features = [components(f, 9) for f in paths]
        for i, path in enumerate(paths[:-1]):
            name = tmp / f"{scene}_s{first+i}"
            images = [load(f) for f in paths[i : i + 2]]
            region_fn = slow_regions if mode == "slow" else fast_regions
            boxes = region_fn(images, features[i : i + 2])
            if mode == "clean":
                boxes = inpaint(path, name, boxes)
            count = len(boxes) if mode == "slow" else len(boxes) // 2
            np.array([[count, 0, 0, 0], *boxes], np.float32).tofile(
                name.with_suffix(".boxes")
            )


def instrument(source, mode):
    # Modify only the temporary source used by the offline replay.
    def insert(marker, code):
        if source.count(marker) != 1:
            raise ValueError(f"Expected one selectMotion marker: {marker}")
        return source.replace(marker, marker + "\n" + code)

    source = insert(
        "constant float4 &motionScale [[buffer(1)]],",
        "constant float4 *regions [[buffer(2)]],",
    )
    if mode == "slow":
        return insert(
            "bool useChroma = hybridChromaticRescueActive;",
            """
        useChroma = false;
        for (int k = 0; k < int(regions[0].x); ++k) {
            float4 box = regions[k + 1];
            if (all(abs(uv - box.xy) < box.zw)) useChroma = true;
        }""",
        )
    return insert(
        "uint motionFlags = selectUseSpec ? selectSpecFlags : uint(motionScale.w + 0.5f);",
        """
    for (int k = 0; k < int(regions[0].x); ++k) {
        float4 pose = regions[k * 2 + 1], feature = regions[k * 2 + 2];
        if (any(abs(uv - pose.xy) > feature.xy)) continue;
        half2 ca = lowAChroma.sample(linearSampler, uv + .5f * pose.zw).rg;
        half2 cb = lowBChroma.sample(linearSampler, uv - .5f * pose.zw).rg;
        half2 target = half2(feature.zw);
        if (max(distance(ca, target), distance(cb, target)) > half(4.0 / 255.0)) continue;
        if ((uint(fma(float(anchorMap.read(gid).r), 255.0f, 0.5f)) & 8u) != 0u) continue;
        detailOut.write(half4(half2(pose.zw), 1.0h, 5.0h), gid);
        return;
    }""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["parity", "chroma", "slow", "fast", "clean"])
    parser.add_argument(
        "--root", type=Path, default=ROOT / ".dev-docs/.build/presentation-qa"
    )
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "parity" and not args.base:
        parser.error("parity requires --base with a reference HybridShaders.metal")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = SOURCE.read_text()
        (tmp / "base.metal").write_text((args.base or SOURCE).read_text())
        if args.mode in ("fast", "slow", "clean"):
            source = instrument(source, args.mode)
            prepare(args.root, tmp, args.mode)
        (tmp / "candidate.metal").write_text(source)
        subprocess.run(
            ["xcrun", "swiftc", "-O", HERE / "Replay.swift", "-o", tmp / "replay"],
            check=True,
        )
        out = args.out or args.root / ("replay_" + args.mode)
        subprocess.run(
            [tmp / "replay", args.root.resolve(), out.resolve(), args.mode],
            cwd=tmp,
            check=True,
        )


if __name__ == "__main__":
    main()
