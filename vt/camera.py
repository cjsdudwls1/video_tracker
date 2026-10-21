"""Virtual camera planner: subject box + energy + beats -> per-frame crop (cx, cy, w, h, angle).

Order of priorities (highest first):
  1. crop stays inside the source frame
  2. subject box stays inside the crop (with a small safety margin)
  3. resolution floor: crop is never smaller than out_size / max_upscale
  4. subject stays centred (smoothing method decides how strictly)
  5. dynamic zoom / tilt from beats and motion
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

from .smoothing import smooth


@dataclass
class Preset:
    name: str
    base_margin: float      # crop height / subject height at rest (bigger = wider shot)
    travel_zoom: float      # zoom-out per (subject-height/s) of travel
    punch_amp: float        # max zoom-in fraction on a punch (0.15 = crop 15% smaller)
    punch_gate: float       # punch only on beats above this quantile of beat_strength x energy
    refractory: float       # min seconds between punches
    decay: float            # punch decay time constant (s)
    tilt_deg: float         # max dutch tilt on punches
    size_sigma: float       # smoothing of the base zoom (s)


PRESETS = {
    "calm": Preset("calm", 1.45, 0.20, 0.0, 1.0, 99, 0.4, 0.0, 1.0),
    "normal": Preset("normal", 1.30, 0.30, 0.10, 0.70, 1.6, 0.32, 0.0, 0.6),
    "dynamic": Preset("dynamic", 1.20, 0.40, 0.18, 0.45, 0.8, 0.24, 3.0, 0.45),
}

MIN_MARGIN_V = 1.06     # subject must fit with >= 3% headroom/footroom
MIN_MARGIN_H = 1.10     # a bit more sideways for arms
DEFAULT_OUT_H = {"9:16": 1920, "4:3": 1080, "16:9": 1080, "1:1": 1080, "3:4": 1440}


def parse_aspect(s: str) -> float:
    a, b = s.split(":")
    return float(a) / float(b)


def output_size(aspect: str, W: int, H: int, out_h: int | None = None):
    a = parse_aspect(aspect)
    h_max = min(H, W / a)
    oh = out_h or DEFAULT_OUT_H.get(aspect, 1080)
    oh = int(min(oh, h_max)) // 2 * 2           # never upscale the widest possible shot
    ow = int(round(oh * a / 2)) * 2
    return ow, oh


def _interp_box(sample_t, union, t):
    out = np.zeros((len(t), 4))
    ok = ~np.isnan(union[:, 0])
    if ok.sum() == 0:
        return None
    for k in range(4):
        out[:, k] = np.interp(t, sample_t[ok], union[ok, k])
    return out


def punch_envelope(t, beats, energy_t, energy_n, p: Preset):
    """Zoom-in punches on strong beats with big movement; returns (env[0..1], events)."""
    env = np.zeros_like(t)
    tilt = np.zeros_like(t)
    events = []
    if p.punch_amp <= 0 or len(beats["times"]) == 0:
        return env, tilt, events
    last = -1e9
    sign = 1.0
    attack = 0.07
    scores = [bs * (0.4 + 0.6 * min(float(np.interp(bt, energy_t, energy_n)), 1.2))
              for bt, bs in zip(beats["times"], beats["strength"])]
    # relative gate: loudness / energy levels differ a lot between videos
    gate = float(np.quantile(scores, p.punch_gate))
    for bt, score in zip(beats["times"], scores):
        if score < gate or bt - last < p.refractory:
            continue
        last = bt
        amp = min(1.0, score)
        rise = np.clip((t - (bt - attack)) / attack, 0, 1)
        rise = rise * rise * (3 - 2 * rise)                      # smoothstep attack, peak on the beat
        fall = np.exp(-np.clip(t - bt, 0, None) / p.decay)
        shape = np.where(t < bt, rise, fall) * amp
        env = np.maximum(env, shape)
        if p.tilt_deg > 0:
            tfall = np.exp(-np.clip(t - bt, 0, None) / (p.decay * 2.2))
            tshape = np.where(t < bt, rise, tfall) * amp * sign
            tilt = np.where(np.abs(tshape) > np.abs(tilt), tshape, tilt)
            sign = -sign
        events.append(dict(t=round(float(bt), 3), score=round(float(score), 3)))
    return env, tilt, events


def _max_tilt(cx, cy, w, h, W, H, want):
    """Largest |angle| <= |want| (deg) keeping the rotated crop inside the frame."""
    lo = np.zeros_like(want)
    hi = np.abs(want)
    for _ in range(12):
        mid = (lo + hi) / 2
        th = np.radians(mid)
        ex = w / 2 * np.cos(th) + h / 2 * np.sin(th)
        ey = w / 2 * np.sin(th) + h / 2 * np.cos(th)
        ok = (cx - ex >= -0.5) & (cx + ex <= W + 0.5) & (cy - ey >= -0.5) & (cy + ey <= H + 0.5)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return np.sign(want) * lo


def plan(info, sample_frames, union, energy, travel, beats, aspect="9:16", preset="normal",
         method="l1", max_upscale=1.0, out_h=None, switch_times=(), smooth_kw=None):
    p = PRESETS[preset] if isinstance(preset, str) else preset
    W, H, fps = info.width, info.height, info.fps
    a = parse_aspect(aspect)
    n = info.n_frames
    t = np.arange(n) / fps
    st = sample_frames / fps
    ow, oh = output_size(aspect, W, H, out_h)

    box = _interp_box(st, union, t)
    if box is None:                                   # nobody detected: static full frame
        box = np.tile([0, 0, W, H], (n, 1)).astype(float)
    bx = (box[:, 0] + box[:, 2]) / 2
    by = (box[:, 1] + box[:, 3]) / 2
    bw = box[:, 2] - box[:, 0]
    bh = box[:, 3] - box[:, 1]

    # ---------------- zoom (crop height) ----------------
    win = lambda s: max(1, int(s * fps)) | 1
    h_need = np.maximum(bh * MIN_MARGIN_V, bw * MIN_MARGIN_H / a)
    h_need = maximum_filter1d(h_need, win(0.3))          # look a bit ahead/behind: no last-moment zoom
    h_base = np.maximum(bh * p.base_margin, bw * p.base_margin / a)
    h_base = gaussian_filter1d(maximum_filter1d(h_base, win(1.0)), p.size_sigma * fps)

    tr = np.interp(t, st, travel)
    h_dyn = h_base * (1 + p.travel_zoom * np.clip(tr, 0, 1.5))
    en_n = np.clip(energy / (np.percentile(energy, 90) + 1e-6), 0, 1.5)
    env, tilt_env, punches = punch_envelope(t, beats, st, en_n, p)
    h_dyn = h_dyn * (1 - p.punch_amp * env)

    h_min_res = oh / max_upscale
    h_max = min(H, W / a)
    lower = np.maximum(h_need, h_min_res)
    # soft-max against the lower bound so clamping doesn't introduce kinks, then hard clamp
    h = h_dyn
    for _ in range(3):
        h = gaussian_filter1d(np.maximum(h, lower), 0.08 * fps)
    h = np.clip(np.maximum(h, lower), None, h_max)
    w = h * a

    # ---------------- position ----------------
    # corridor: subject inside crop (with min margin) AND crop inside frame
    padx = 0.025 * w      # < (MIN_MARGIN_H-1)/2, so the corridor is feasible whenever h >= h_need
    pady = 0.015 * h
    # (bounds are clipped into the frame range first, so a subject touching the frame edge is
    #  still "feasible" - only a subject wider/taller than the crop is not)
    lo_x = np.clip(box[:, 2] + padx - w / 2, w / 2, W - w / 2)
    hi_x = np.clip(box[:, 0] - padx + w / 2, w / 2, W - w / 2)
    lo_y = np.clip(box[:, 3] + pady - h / 2, h / 2, H - h / 2)
    hi_y = np.clip(box[:, 1] - pady + h / 2, h / 2, H - h / 2)
    # Where the subject can't fit even in the widest crop (3 people in 9:16 from landscape, a body
    # taller than a 4:3 crop from portrait) there is no corridor: keep the crop in frame, aim at the
    # union centre horizontally and at the *head* vertically (cut feet rather than faces), and let
    # the smoother work freely instead of pinning the path (pinning = shake).
    tx = bx.copy()
    ty = by.copy()
    bad_x = lo_x > hi_x
    bad_y = lo_y > hi_y
    ty[bad_y] = box[bad_y, 1] - 0.04 * h[bad_y] + h[bad_y] / 2
    lo_x[bad_x], hi_x[bad_x] = w[bad_x] / 2, W - w[bad_x] / 2
    lo_y[bad_y], hi_y[bad_y] = h[bad_y] / 2, H - h[bad_y] / 2
    for ts in switch_times:                          # let the camera travel to a re-assigned target
        m = (t >= ts) & (t < ts + 0.8)
        lo_x[m], hi_x[m] = w[m] / 2, W - w[m] / 2
        lo_y[m], hi_y[m] = h[m] / 2, H - h[m] / 2

    kw = smooth_kw or {}
    if method == "l1":
        cx = smooth("l1", tx / H, fps, lo_x / H, hi_x / H, **kw) * H
        cy = smooth("l1", ty / H, fps, lo_y / H, hi_y / H, **kw) * H
    else:
        cx = smooth(method, tx / H, fps, **kw) * H
        cy = smooth(method, ty / H, fps, **kw) * H
    cx = np.clip(cx, w / 2, W - w / 2)
    cy = np.clip(cy, h / 2, H - h / 2)

    # ---------------- tilt ----------------
    angle = tilt_env * p.tilt_deg
    if p.tilt_deg > 0:
        lim = np.abs(_max_tilt(cx, cy, w, h, W, H, np.full(n, p.tilt_deg)))
        lim = gaussian_filter1d(minimum_filter1d(lim, win(0.4)), 0.1 * fps)
        angle = np.clip(angle, -lim, lim)
        angle = _max_tilt(cx, cy, w, h, W, H, angle)

    return dict(
        t=t, cx=cx, cy=cy, w=w, h=h, angle=angle, out_w=ow, out_h=oh,
        subject=box, h_need=h_need, h_min_res=h_min_res, h_max=h_max, punches=punches,
        res_limited=float(np.mean(h <= h_min_res + 1)), infeasible=float(np.mean(bad_x | bad_y)), frame_limited=float(np.mean(h >= h_max - 1)),
        preset=asdict(p), method=method, aspect=aspect, max_upscale=max_upscale,
    )
