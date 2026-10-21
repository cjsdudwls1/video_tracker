"""Cheap clothing-colour appearance descriptor used for re-identification.

Descriptor = concatenation of sqrt-normalised HSV histograms over head / torso / legs regions
(located with pose keypoints when available). With the per-region sqrt weights below,
dot(a, b) == weighted Bhattacharyya coefficient in [0, 1].
"""
from __future__ import annotations

import cv2
import numpy as np

H_BINS, S_BINS, V_BINS = 12, 4, 4
REGION_W = {"head": 0.2, "torso": 0.45, "legs": 0.35}
REGIONS = tuple(REGION_W)
DIM = H_BINS * S_BINS * V_BINS * len(REGIONS)

# COCO keypoint indices
SHOULDERS, HIPS, KNEES, ANKLES = (5, 6), (11, 12), (13, 14), (15, 16)


def _pts(k, idx, thr=0.4):
    p = k[list(idx)]
    p = p[p[:, 2] > thr]
    return p[:, :2] if len(p) else None


def regions(box, kpts):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    sh, hp = _pts(kpts, SHOULDERS), _pts(kpts, HIPS)
    lo = _pts(kpts, ANKLES)
    if lo is None:
        lo = _pts(kpts, KNEES)
    if sh is not None and hp is not None:
        ys, yh = sh[:, 1].mean(), hp[:, 1].mean()
        xs = np.concatenate([sh[:, 0], hp[:, 0]])
        tx1, tx2 = xs.min(), xs.max()
        pad = 0.15 * (tx2 - tx1)
        torso = (tx1 + pad, ys, tx2 - pad, yh)
        ly2 = lo[:, 1].max() if lo is not None else y2
        legs = (tx1, yh, tx2, ly2)
        head = (cx - 0.2 * w, y1, cx + 0.2 * w, ys)
    else:
        torso = (cx - 0.25 * w, y1 + 0.2 * h, cx + 0.25 * w, y1 + 0.5 * h)
        legs = (cx - 0.25 * w, y1 + 0.55 * h, cx + 0.25 * w, y1 + 0.95 * h)
        head = (cx - 0.2 * w, y1, cx + 0.2 * w, y1 + 0.15 * h)
    return {"head": head, "torso": torso, "legs": legs}


def describe(frame: np.ndarray, box, kpts) -> np.ndarray:
    H, W = frame.shape[:2]
    out = []
    for name, (rx1, ry1, rx2, ry2) in regions(box, kpts).items():
        rx1, rx2 = int(max(0, min(rx1, rx2))), int(min(W, max(rx1, rx2)))
        ry1, ry2 = int(max(0, min(ry1, ry2))), int(min(H, max(ry1, ry2)))
        hist = np.zeros(H_BINS * S_BINS * V_BINS, np.float32)
        if rx2 - rx1 >= 4 and ry2 - ry1 >= 4:
            hsv = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [H_BINS, S_BINS, V_BINS],
                                [0, 180, 0, 256, 0, 256]).ravel()
            s = hist.sum()
            if s > 0:
                hist = np.sqrt(hist / s)
        out.append(np.sqrt(REGION_W[name]) * hist)
    return np.concatenate(out).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def normalize_mean(feats: np.ndarray) -> np.ndarray:
    """Average several descriptors and re-normalise each region so self-similarity stays 1."""
    m = feats.mean(axis=0)
    n = H_BINS * S_BINS * V_BINS
    out = []
    for i, name in enumerate(REGIONS):
        seg = m[i * n:(i + 1) * n]
        norm = np.linalg.norm(seg)
        out.append(seg / norm * np.sqrt(REGION_W[name]) if norm > 0 else seg)
    return np.concatenate(out)


def overlap_ratio(boxes: np.ndarray) -> np.ndarray:
    """For each box: max fraction of its area covered by any other box (occlusion proxy)."""
    n = len(boxes)
    r = np.zeros(n, np.float32)
    if n < 2:
        return r
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in range(n):
        ix1 = np.maximum(boxes[i, 0], boxes[:, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[:, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[:, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[:, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        inter[i] = 0
        r[i] = inter.max() / max(area[i], 1e-6)
    return r
