"""Offline 4K 420v icon matching experiment. No production rendering or timing claims.
Run with Python 3, NumPy, opencv-python. Output is CSV. Only the scoring
step sees the withheld source frame. All coordinates are in native pixels.
"""
import argparse
import csv
import sys
from pathlib import Path
import cv2 as cv
import numpy as np


def load(f):
    d = np.fromfile(f, np.uint8)
    if d.size != 3840 * 2160 * 3 // 2:
        raise ValueError(f"Expected packed 3840x2160 420v: {f}")
    return (
        d[:8294400].reshape(2160, 3840),
        d[8294400:].reshape(1080, 1920, 2).astype(np.float32) - 128,
    )


def frames(folder, start):
    paths = []
    for i in range(start, start + 3):
        (path,) = folder.glob(f"snap{i}_*prev.nv12")
        paths.append(path)
    follow = [path.with_name(path.name.replace("_prev", "_curr")) for path in paths]
    for i in range(2):
        if follow[i].read_bytes() != paths[i + 1].read_bytes():
            raise ValueError(f"Broken source sequence at {paths[i]}")
    return paths + [follow[-1]]


# Feature columns: centroid x/y, box w/h and area in chroma grid,
# median Cb/Cr, modal Y, then a normalized 8x8 occupancy descriptor.
def components(f, k):
    y, u = load(f)
    n, l, s, c = cv.connectedComponentsWithStats(
        (np.sum(u * u, axis=-1) >= k * k).astype("uint8")
    )
    out = []
    for i in np.where(
        (s[:, 4] > 20) & (s[:, 4] < 1000) & (s[:, 2] < 48) & (s[:, 3] < 48)
    )[0]:
        x, j, w, h, a = s[i]
        if min(w, h) < 5 or max(w, h) > 2 * min(w, h) or a < w * h * 0.4:
            continue
        m = l[j : j + h, x : x + w] == i
        uv = u[j : j + h, x : x + w][m]
        yy = y[2 * j : 2 * (j + h) : 2, 2 * x : 2 * (x + w) : 2][m]
        col = np.median(uv, axis=0)
        bg = u[max(0, j - 4) : j + h + 4, max(0, x - 4) : x + w + 4]
        border = np.concatenate((bg[0], bg[-1], bg[:, 0], bg[:, -1]))
        if np.median(np.linalg.norm(border - col, axis=1)) < 6:
            continue
        core = yy[np.linalg.norm(uv - col, axis=1) < 1.5]
        if len(core) < 20 or np.bincount(core).max() < 0.4 * len(core):
            continue
        out.append(
            [
                *(c[i] * 2 + 0.5),
                w,
                h,
                a,
                *col,
                np.bincount(core).argmax(),
                *cv.resize(
                    m.astype("float32"), (8, 8), interpolation=cv.INTER_AREA
                ).ravel(),
            ]
        )
    return np.array(out).reshape(-1, 72)


def match(a, b):
    if not len(a) or not len(b):
        return []
    d = a[:, None] - b
    span = np.linalg.norm(d[:, :, :2], axis=-1)
    shape = np.mean(abs(d[:, :, 8:]), axis=-1)
    delta = np.max(abs(d[:, :, 5:7]), axis=-1)
    size = np.max(abs(np.log(a[:, None, 2:5] / b[:, 2:5])), axis=-1)
    cost = span / 3000 + shape + size * 0.25 + delta * 0.06 + abs(d[:, :, 7]) * 0.01
    cost[
        (span > 800)
        | (size > 0.25)
        | (delta > 2)
        | (abs(d[:, :, 7]) > 6)
        | (shape > 0.18)
    ] = 100
    pairs = []
    for i, j in enumerate(cost.argmin(axis=1)):
        if cost[i, j] > 0.34 or i != cost[:, j].argmin() or span[i, j] < 60:
            continue
        if (cost[i] < cost[i, j] + 0.045).sum() > 1 or (
            cost[:, j] < cost[i, j] + 0.045
        ).sum() > 1:
            continue
        pairs.append((i, j))
    return pairs


def history_mid(previous, left, right, step):
    # Lagrange interpolation through times -1, 0, step, evaluated at step/2.
    return (left + right) * 0.5 - step / (4 * (step + 1)) * (
        right - left - step * (left - previous)
    )


def measure(folder, k, writer):
    fast = folder / "overhead-icon-diag-fast" / "frames"
    for scene, src, first in [
        ("road", fast, 1),
        ("char", fast, 4),
        ("pole", folder / "overhead-icon-diag" / "frames", 4),
    ]:
        fs = [components(f, k) for f in frames(src, first)]
        for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
            a, b = fs[i], fs[j]
            history = {q: p for p, q in match(fs[i - 1], a)} if i else {}
            for p, q in match(a, b):
                x, y = a[p, :2], b[q, :2]
                linear = (x + y) / 2
                quad = (
                    history_mid(fs[i - 1][history[p], :2], x, y, j - i)
                    if p in history
                    else None
                )
                pred = [*x, *y, *linear, *(quad if quad is not None else [None, None])]
                status = "no_truth"
                e0 = e1 = None
                if j - i == 2:
                    # Only score if both links independently identify the same component.
                    h = fs[i + 1]
                    forward = dict(match(a, h))
                    back = {v: u for u, v in match(h, b)}
                    status = "unverified"
                    if p in forward and forward[p] == back.get(q):
                        ref = h[forward[p], :2]
                        e0 = np.linalg.norm(linear - ref)
                        if quad is not None:
                            e1 = np.linalg.norm(quad - ref)
                        status = "linked"
                writer.writerow(
                    [
                        scene,
                        i,
                        j,
                        status,
                        *[
                            "" if v is None else round(float(v), 3)
                            for v in [*pred, e0, e1]
                        ],
                    ]
                )


def peak_pair(a, b, xy, r, limit):
    # UV coordinates at half resolution. Exclude the winner's neighborhood
    # before computing the runner-up, to avoid counting the same peak twice.
    x, y = np.rint(xy / 2).astype(int)
    if min(x, y, a.shape[1] - x, a.shape[0] - y) < r:
        return None
    template = a[y - r : y + r, x - r : x + r]
    x0, y0 = max(0, x - r - limit // 2), max(0, y - r - limit // 2)
    region = b[y0 : y + r + limit // 2, x0 : x + r + limit // 2]
    scores = cv.matchTemplate(region, template, cv.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv.minMaxLoc(scores)
    scores[max(0, j - r) : j + r, max(0, i - r) : i + r] = -1
    second = float(scores.max())
    if best < 0.6 or best - second < 0.12:
        return None
    return xy + 2 * np.array([i + x0 + r - x, j + y0 + r - y]), best, second


def verified(a, b, xy, r, limit=400):
    hit = peak_pair(a, b, xy, r, limit)
    if hit is None:
        return None
    reverse = peak_pair(b, a, hit[0], r, limit)
    if reverse is None or np.linalg.norm(reverse[0] - xy) > 4:
        return None
    return hit


def correlations(folder, k, writer):
    writer.writerow(
        "scene from to x y matchedX matchedY best second linearError historyError".split()
    )
    for scene, name, first in [
        ("road", "overhead-icon-diag-fast", 1),
        ("char", "overhead-icon-diag-fast", 4),
        ("pole", "overhead-icon-diag", 4),
    ]:
        paths = frames(folder / name / "frames", first)
        src = [load(f)[1] for f in paths]
        features = [components(f, k) for f in paths]
        for i, j in [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (1, 3)]:
            for feature in features[i]:
                xy = feature[:2]
                r = int(np.ceil(max(feature[2:4]) / 2)) + 3
                hit = verified(src[i], src[j], xy, r, 400 * abs(j - i))
                if hit is None or np.linalg.norm(hit[0] - xy) < 60:
                    continue
                dest, score, second = hit
                metrics = ["", ""]
                if (i, j) == (1, 3):
                    prev = verified(src[1], src[0], xy, r)
                    linear = (xy + dest) * 0.5
                    quad = (
                        history_mid(prev[0], xy, dest, 2) if prev is not None else None
                    )
                    # Estimate reference independently from both sides on the withheld frame.
                    left = verified(src[1], src[2], xy, r)
                    right = verified(src[3], src[2], dest, r)
                    if left and right and np.linalg.norm(left[0] - right[0]) <= 4:
                        ref = (left[0] + right[0]) * 0.5
                        metrics[0] = round(np.linalg.norm(linear - ref), 3)
                        if quad is not None:
                            metrics[1] = round(np.linalg.norm(quad - ref), 3)
                writer.writerow(
                    [scene, i, j, *np.round([*xy, *dest, score, second], 3), *metrics]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".dev-docs/.build/presentation-qa",
    )
    parser.add_argument("--threshold", type=float, default=9)
    parser.add_argument(
        "--correlation",
        action="store_true",
        help="Run reverse-checked UV template search",
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.correlation:
        correlations(args.root, args.threshold, writer)
        sys.exit(0)
    writer.writerow(
        "scene left right evaluation ax ay bx by linearX linearY historyX historyY linearError historyError".split()
    )
    measure(args.root, args.threshold, writer)
