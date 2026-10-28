"""Effect layer on top of an auto draft: zoom punches / dutch tilts at positions the user picks.

Workflow (VLLO-like): analyze.py makes a draft camera (follow + zoom, no effects) and lists the
beat markers; the user chooses where effects go; this module bakes them into a new crop JSON;
render.py renders it. The draft itself is never modified.

Effect = {"t": seconds, "type": "punch" | "tilt" | "both", "strength": "light" | "mid" | "strong"}
"""
from __future__ import annotations

import copy

import numpy as np

from .camera import _max_tilt, _tilt_fit_scale

STRENGTH = {  # punch: crop shrinks by this fraction, tilt: degrees
    "light": dict(punch=0.08, tilt=2.0),
    "mid": dict(punch=0.13, tilt=3.5),
    "strong": dict(punch=0.18, tilt=5.0),
}
TIER_STRENGTH = {3: "strong", 2: "mid", 1: "light", 0: "light"}
ATTACK = 0.07          # s, ramp-in that peaks exactly on the beat
PUNCH_DECAY = 0.24     # s
TILT_DECAY = 0.53      # s
TILT_MAX_ZOOM = 0.8    # zoom in at most 20% to make room for a tilt
SNAP = 0.15            # s, snap a chosen time to a beat marker this close


def pulse(t, t0, decay):
    rise = np.clip((t - (t0 - ATTACK)) / ATTACK, 0, 1)
    rise = rise * rise * (3 - 2 * rise)
    fall = np.exp(-np.clip(t - t0, 0, None) / decay)
    return np.where(t < t0, rise, fall)


def snap(t, markers, tol=SNAP):
    if not markers:
        return t, None
    ts = np.array([m["t"] for m in markers])
    i = int(np.argmin(np.abs(ts - t)))
    return (float(ts[i]), markers[i]) if abs(ts[i] - t) <= tol else (t, None)


def select_beats(markers, start=0.0, end=1e9, min_tier=2):
    """All beat markers in [start, end] with tier >= min_tier (bulk add for a section)."""
    return [m for m in markers if start <= m["t"] <= end and m["tier"] >= min_tier]


def apply(cj: dict, effects: list[dict], protect_body=True) -> dict:
    """Return a new crop JSON with effects baked into the frames (cj is not modified)."""
    W, H = cj["source"]["width"], cj["source"]["height"]
    fr = cj["frames"]
    t = np.array([f["t"] for f in fr])
    cx = np.array([f["cx"] for f in fr]) * W
    cy = np.array([f["cy"] for f in fr]) * H
    w = np.array([f["w"] for f in fr]) * W
    h = np.array([f["h"] for f in fr]) * H
    angle = np.array([f["angle"] for f in fr], float)

    markers = cj.get("beats", {}).get("markers", [])
    punch = np.zeros_like(t)
    tilt = np.zeros_like(t)
    sign = 1.0
    baked = []
    for e in sorted(effects, key=lambda e: e["t"]):
        t0, mk = snap(float(e["t"]), markers) if e.get("snap", True) else (float(e["t"]), None)
        strength = e.get("strength") or TIER_STRENGTH[mk["tier"] if mk else 1]
        s = STRENGTH[strength]
        kind = e.get("type", "both")
        if kind in ("punch", "both"):
            punch = np.maximum(punch, s["punch"] * pulse(t, t0, PUNCH_DECAY))
        if kind in ("tilt", "both"):
            sh = s["tilt"] * sign * pulse(t, t0, TILT_DECAY)
            tilt = np.where(np.abs(sh) > np.abs(tilt), sh, tilt)
            sign = -sign
        baked.append(dict(t=round(t0, 3), type=kind, strength=strength, snapped=mk is not None))

    k = 1 - punch
    if protect_body and cj.get("subject"):
        # never punch so far that the dancers leave the (shrunk, centred) crop
        sb = np.array(cj["subject"], float) * [W, H, W, H]
        need = np.maximum(2 * np.maximum(cx - sb[:, 0], sb[:, 2] - cx) / w,
                          2 * np.maximum(cy - sb[:, 1], sb[:, 3] - cy) / h) * 1.03
        k = np.maximum(k, np.minimum(need, 1.0))
    w, h = w * k, h * k

    # tilt: make room by zooming in (crop inside the frame), unless the shot is already padded
    padded = (w > W + 1) | (h > H + 1)
    kt = np.maximum(_tilt_fit_scale(cx, cy, w, h, W, H, tilt), TILT_MAX_ZOOM)
    kt[padded | (tilt == 0)] = 1.0
    w, h = w * kt, h * kt
    tilt = np.where(padded, tilt, _max_tilt(cx, cy, w, h, W, H, tilt))
    angle = angle + tilt

    out = copy.deepcopy(cj)
    for i, f in enumerate(out["frames"]):
        f["w"], f["h"] = round(float(w[i] / W), 5), round(float(h[i] / H), 5)
        f["angle"] = round(float(angle[i]), 3)
    out["effects"] = baked
    return out
