"""Sparse, editable keyframes <-> dense per-frame crop path.

The editor (VLLO-style) works on a handful of keyframes per clip; the renderer needs one crop per
frame. The automatic draft is per-frame, so it is simplified into keyframes (Ramer-Douglas-Peucker
on the interpolated curve), and keyframes are expanded back with monotone cubic interpolation
(Fritsch-Carlson / PCHIP: smooth, never overshoots between keyframes, so a user keyframe never makes
the camera swing past it).

Keyframe = {"t": s, "cx": 0..1, "cy": 0..1, "zoom": z, "src": "auto" | "user"}
  cx, cy: crop centre normalised to the source frame; zoom: 1.0 = widest crop of the aspect inside
  the frame, 2.0 = 2x in, < 1 = wider than the frame (padded).
"""
from __future__ import annotations

import numpy as np

from .camera import parse_aspect

CHANNELS = ("cx", "cy", "zoom")


def pchip(x, y, xq):
    """Monotone cubic interpolation (Fritsch-Carlson), constant extrapolation. Mirrors app.js."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xq = np.asarray(xq, float)
    n = len(x)
    if n == 0:
        return np.zeros_like(xq)
    if n == 1:
        return np.full_like(xq, y[0])
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(n)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    xc = np.clip(xq, x[0], x[-1])
    k = np.clip(np.searchsorted(x, xc, side="right") - 1, 0, n - 2)
    hk = h[k]
    s = (xc - x[k]) / hk
    h00 = (1 + 2 * s) * (1 - s) ** 2
    h10 = s * (1 - s) ** 2
    h01 = s * s * (3 - 2 * s)
    h11 = s * s * (s - 1)
    return h00 * y[k] + h10 * hk * m[k] + h01 * y[k + 1] + h11 * hk * m[k + 1]


def _rdp(t, pts, tol, keep):
    """Indices to keep so that re-interpolating between them stays within tol (per channel)."""
    keep[0] = keep[-1] = True
    stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = slice(a, b + 1)
        lin = pts[a] + (pts[b] - pts[a]) * ((t[seg] - t[a]) / (t[b] - t[a]))[:, None]
        err = np.max(np.abs(pts[seg] - lin) / tol, axis=1)
        i = int(np.argmax(err))
        if err[i] > 1.0:
            keep[a + i] = True
            stack += [(a, a + i), (a + i, b)]
    return keep


def from_plan(plan: dict, W: int, H: int, tol_pos=0.012, tol_zoom=0.015, min_gap=0.25) -> list[dict]:
    """Dense camera plan -> keyframes. Tolerances are fractions of the crop size / zoom."""
    a = parse_aspect(plan["aspect"])
    h_max = min(H, W / a)
    t = np.asarray(plan["t"])
    cx, cy, h = plan["cx"] / W, plan["cy"] / H, np.asarray(plan["h"])
    zoom = h_max / h
    # position tolerance relative to crop size, so a tight shot gets proportionally finer keyframes
    pts = np.stack([cx / (h / H * a * H / W), cy / (h / H), np.log(zoom)], 1)
    keep = _rdp(t, pts, np.array([tol_pos, tol_pos, tol_zoom]), np.zeros(len(t), bool))
    idx = np.where(keep)[0]
    # thin out keyframes closer than min_gap (keep the first and last)
    out = [idx[0]]
    for i in idx[1:-1]:
        if t[i] - t[out[-1]] >= min_gap:
            out.append(i)
    if idx[-1] != out[-1]:
        out.append(idx[-1])
    return [dict(t=round(float(t[i]), 3), cx=round(float(cx[i]), 5), cy=round(float(cy[i]), 5),
                 zoom=round(float(zoom[i]), 4), src="auto") for i in out]


def to_dense(keyframes: list[dict], n_frames: int, fps: float, aspect: str, W: int, H: int):
    """Keyframes -> per-frame cx, cy, w, h in pixels (crop kept inside the frame, or the frame kept
    inside the crop when it is wider than the frame)."""
    a = parse_aspect(aspect)
    h_max = min(H, W / a)
    t = np.arange(n_frames) / fps
    kf = sorted(keyframes, key=lambda k: k["t"])
    kt = [k["t"] for k in kf]
    cx = pchip(kt, [k["cx"] for k in kf], t) * W
    cy = pchip(kt, [k["cy"] for k in kf], t) * H
    # interpolate zoom in log space: equal-feeling zoom speed in and out
    zoom = np.exp(pchip(kt, np.log([max(k["zoom"], 0.05) for k in kf]), t))
    h = h_max / zoom
    w = h * a
    cx = np.clip(cx, np.minimum(w / 2, W - w / 2), np.maximum(w / 2, W - w / 2))
    cy = np.clip(cy, np.minimum(h / 2, H - h / 2), np.maximum(h / 2, H - h / 2))
    return t, cx, cy, w, h
