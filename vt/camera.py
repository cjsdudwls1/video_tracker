"""Virtual camera planner: subject box + energy + beats -> per-frame crop (cx, cy, w, h, angle).

Order of priorities (highest first):
  1. crop stays inside the source frame
  2. subject box stays inside the crop (with a small safety margin)
  3. resolution floor: crop is never smaller than out_size / max_upscale
  4. subject stays centred (smoothing method decides how strictly)
  5. dynamic zoom / tilt from beats and motion
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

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
    # tilt strength of a punch:
    #   "score" - proportional to the raw beat x energy score (saturates, most punches hit the max)
    #   "rank"  - proportional to the beat's percentile rank in this video (55% beat -> 55% tilt)
    #   "tier"  - stepped by rank, (min_rank, fraction of tilt_deg) from tilt_tiers
    tilt_mode: str = "score"
    tilt_tiers: tuple = ((0.45, 0.4), (0.75, 0.7), (0.90, 1.0))
    # no room to tilt (crop already fills the frame):
    #   "limit" - tilt less;  "zoom" - zoom in just enough for the tilted crop to fit
    tilt_room: str = "limit"
    tilt_max_zoom: float = 0.8      # "zoom": crop never shrinks below this fraction for a tilt
    # l1 path: multiplier on the velocity/accel/jerk penalties (>1 = camera holds still longer,
    # <1 = camera follows the dancer closely)
    path_stiffness: float = 1.0
    # zoom lock (drafts): the user picks one zoom; the crop size stays within +-zoom_band of it and
    # people may get cut rather than breaking the band. None = old behaviour (fit the people).
    zoom_band: float | None = None


PRESETS = {
    "calm": Preset("calm", 1.45, 0.20, 0.0, 1.0, 99, 0.4, 0.0, 1.0),
    "normal": Preset("normal", 1.30, 0.30, 0.10, 0.70, 1.6, 0.32, 0.0, 0.6),
    # stepped tilt by beat rank (top 55% -> 2 deg, top 25% -> 3.5, top 10% -> 5), zooms in for room
    "dynamic": Preset("dynamic", 1.20, 0.40, 0.18, 0.45, 0.8, 0.24, 5.0, 0.45,
                      tilt_mode="tier", tilt_room="zoom"),
}
# Auto drafts (girlfriend feedback): camera follow + zoom only, no beat effects - effects are added
# by the user afterwards at positions she picks (effects.py). Three clearly different motion levels.
# All three share the user's zoom; they differ in how much the camera moves and how much the zoom
# may breathe around it (low: fixed, mid: +-5%, high: +-10%).
PRESETS["low"] = Preset("low", 1.30, 0.10, 0.0, 1.0, 99, 0.4, 0.0, 2.0, path_stiffness=6.0,
                        zoom_band=0.0)
PRESETS["mid"] = Preset("mid", 1.30, 0.30, 0.0, 1.0, 99, 0.4, 0.0, 0.8, path_stiffness=1.0,
                        zoom_band=0.05)
PRESETS["high"] = Preset("high", 1.30, 0.55, 0.0, 1.0, 99, 0.4, 0.0, 0.35, path_stiffness=0.35,
                         zoom_band=0.10)
AUTO_ZOOM_MARGIN = 1.30
DRAFTS = ("low", "mid", "high")
# earlier variants, kept for comparison
PRESETS["dyn_score"] = replace(PRESETS["dynamic"], name="dyn_score", tilt_deg=3.0, tilt_mode="score",
                               tilt_room="limit")
PRESETS["dyn_rank"] = replace(PRESETS["dynamic"], name="dyn_rank", tilt_mode="rank", tilt_room="limit")
PRESETS["dyn_tier"] = replace(PRESETS["dynamic"], name="dyn_tier", tilt_room="limit")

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


def beat_scores(beats, energy_t, energy_n):
    """Per beat: music strength x dancer motion energy, and its percentile rank in the video."""
    times = np.asarray(beats["times"], float)
    scores = np.array([bs * (0.4 + 0.6 * min(float(np.interp(bt, energy_t, energy_n)), 1.2))
                       for bt, bs in zip(times, beats["strength"])])
    rank = (np.argsort(np.argsort(scores)) + 0.5) / max(len(scores), 1)   # percentile rank in [0, 1]
    return times, scores, rank


def punch_envelope(t, beats, energy_t, energy_n, p: Preset):
    """Zoom-in punches on strong beats with big movement; returns (env[0..1], events)."""
    env = np.zeros_like(t)
    tilt = np.zeros_like(t)
    events = []
    if p.punch_amp <= 0 or len(beats["times"]) == 0:
        return env, tilt, events
    sign = 1.0
    attack = 0.07
    times, scores, rank = beat_scores(beats, energy_t, energy_n)
    # relative gate: loudness / energy levels differ a lot between videos
    gate = float(np.quantile(scores, p.punch_gate))
    # strongest beats first, so a weak punch never blocks a stronger beat inside the refractory gap
    chosen = []
    for k in np.argsort(-scores):
        if scores[k] < gate:
            break
        if all(abs(times[k] - times[j]) >= p.refractory for j in chosen):
            chosen.append(k)
    for k in sorted(chosen):
        bt, score = times[k], scores[k]
        amp = min(1.0, score)
        rise = np.clip((t - (bt - attack)) / attack, 0, 1)
        rise = rise * rise * (3 - 2 * rise)                      # smoothstep attack, peak on the beat
        fall = np.exp(-np.clip(t - bt, 0, None) / p.decay)
        shape = np.where(t < bt, rise, fall) * amp
        env = np.maximum(env, shape)
        tilt_amp = 0.0
        if p.tilt_deg > 0:
            if p.tilt_mode == "rank":
                tilt_amp = float(rank[k])
            elif p.tilt_mode == "tier":
                tilt_amp = max([f for q, f in p.tilt_tiers if rank[k] >= q], default=0.0)
            else:
                tilt_amp = amp
            tfall = np.exp(-np.clip(t - bt, 0, None) / (p.decay * 2.2))
            tshape = np.where(t < bt, rise, tfall) * tilt_amp * sign
            tilt = np.where(np.abs(tshape) > np.abs(tilt), tshape, tilt)
            sign = -sign
        events.append(dict(t=round(float(bt), 3), score=round(float(score), 3),
                           rank=round(float(rank[k]), 3), tilt=round(float(tilt_amp * p.tilt_deg), 2)))
    return env, tilt, events


def _tilt_fit_scale(cx, cy, w, h, W, H, angle):
    """Scale (<=1) of the crop, around its centre, so the crop rotated by `angle` stays in frame."""
    th = np.radians(np.abs(angle))
    ex = w / 2 * np.cos(th) + h / 2 * np.sin(th)
    ey = w / 2 * np.sin(th) + h / 2 * np.cos(th)
    kx = np.minimum(cx, W - cx) / np.maximum(ex, 1e-6)
    ky = np.minimum(cy, H - cy) / np.maximum(ey, 1e-6)
    return np.clip(np.minimum(kx, ky), 0, 1)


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


def auto_zoom(union, aspect, W, H):
    """Zoom (1.0 = widest crop of this aspect inside the frame) at which the targets fill the crop
    with AUTO_ZOOM_MARGIN on a typical frame. Used when the user hasn't picked a zoom."""
    a = parse_aspect(aspect)
    ok = ~np.isnan(union[:, 0])
    if not ok.any():
        return 1.0
    bh = union[ok, 3] - union[ok, 1]
    bw = union[ok, 2] - union[ok, 0]
    h = np.median(np.maximum(bh, bw / a)) * AUTO_ZOOM_MARGIN
    return round(float(min(H, W / a) / h), 2)


def plan(info, sample_frames, union, energy, travel, beats, aspect="9:16", preset="normal",
         method="l1", max_upscale=None, out_h=None, switch_times=(), smooth_kw=None, overflow="pad",
         zoom=None):
    """zoom: user zoom for zoom-locked presets (1.0 = widest crop inside the frame, 2.0 = 2x in,
    <1 = wider than the frame, padded). None -> auto_zoom()."""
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
    # smooth upper envelope: look ahead/behind (no last-moment zoom) and don't breathe with every
    # arm swing - the containment bound often *is* the zoom path (groups, padded shots)
    h_need = gaussian_filter1d(maximum_filter1d(h_need, win(1.2)), 0.25 * fps)
    h_base = np.maximum(bh * p.base_margin, bw * p.base_margin / a)
    h_base = gaussian_filter1d(maximum_filter1d(h_base, win(1.0)), p.size_sigma * fps)

    tr = np.interp(t, st, travel)
    h_dyn = h_base * (1 + p.travel_zoom * np.clip(tr, 0, 1.5))
    en_n = np.clip(energy / (np.percentile(energy, 90) + 1e-6), 0, 1.5)
    env, tilt_env, punches = punch_envelope(t, beats, st, en_n, p)
    h_dyn = h_dyn * (1 - p.punch_amp * env)

    h_min_res = oh / max_upscale if max_upscale else 0.0
    h_max = min(H, W / a)
    lower = np.maximum(h_need, h_min_res)
    # pad: never cut people - grow the crop past the frame when needed (renderer fills the outside)
    upper = np.maximum(h_max, h_need) if overflow == "pad" else np.full(n, h_max)
    # soft-max against the lower bound so clamping doesn't introduce kinks, then hard clamp
    h = h_dyn
    for _ in range(3):
        h = gaussian_filter1d(np.clip(np.maximum(h, lower), None, upper), 0.08 * fps)
    h = np.minimum(np.maximum(h, lower), upper)
    if p.zoom_band is not None:
        # zoom lock: keep the shape of the automatic zoom (zoom out while travelling, ...) but
        # squeeze it into +-band around the user's zoom. People may be cut - that's the deal.
        zoom = zoom or auto_zoom(union, aspect, W, H)
        base = h_max / zoom
        rel = h_dyn / np.median(h_dyn)
        h = base * np.clip(rel, 1 - p.zoom_band, 1 + p.zoom_band)
        h = gaussian_filter1d(h, 0.1 * fps) if p.zoom_band > 0 else h
    w = h * a

    # ---------------- position ----------------
    # frame constraint: crop inside the frame, or - if the crop is bigger than the frame - the
    # frame inside the crop (no point showing padding on one side while cutting the other)
    flo_x, fhi_x = np.minimum(w / 2, W - w / 2), np.maximum(w / 2, W - w / 2)
    flo_y, fhi_y = np.minimum(h / 2, H - h / 2), np.maximum(h / 2, H - h / 2)
    # corridor: subject inside crop (with min margin) AND frame constraint
    padx = 0.025 * w      # < (MIN_MARGIN_H-1)/2, so the corridor is feasible whenever h >= h_need
    pady = 0.015 * h
    # (bounds are clipped into the frame range first, so a subject touching the frame edge is
    #  still "feasible" - only a subject wider/taller than the crop is not)
    # zoom-locked crops are tight, so the corridor follows the raw box edges and would pass detector
    # noise straight into the path -> use a smoothed box for the corridor there (cuts are accepted)
    cb = gaussian_filter1d(box, 0.2 * fps, axis=0) if p.zoom_band is not None else box
    lo_x = np.clip(cb[:, 2] + padx - w / 2, flo_x, fhi_x)
    hi_x = np.clip(cb[:, 0] - padx + w / 2, flo_x, fhi_x)
    lo_y = np.clip(cb[:, 3] + pady - h / 2, flo_y, fhi_y)
    hi_y = np.clip(cb[:, 1] - pady + h / 2, flo_y, fhi_y)
    # Where the subject can't fit even in the widest crop (3 people in 9:16 from landscape, a body
    # taller than a 4:3 crop from portrait) there is no corridor: keep the crop in frame, aim at the
    # union centre horizontally and at the *head* vertically (cut feet rather than faces), and let
    # the smoother work freely instead of pinning the path (pinning = shake).
    tx = bx.copy()
    ty = by.copy()
    bad_x = lo_x > hi_x
    bad_y = lo_y > hi_y
    ty[bad_y] = box[bad_y, 1] - 0.04 * h[bad_y] + h[bad_y] / 2
    lo_x[bad_x], hi_x[bad_x] = flo_x[bad_x], fhi_x[bad_x]
    lo_y[bad_y], hi_y[bad_y] = flo_y[bad_y], fhi_y[bad_y]
    for ts in switch_times:                          # let the camera travel to a re-assigned target
        m = (t >= ts) & (t < ts + 0.8)
        lo_x[m], hi_x[m] = flo_x[m], fhi_x[m]
        lo_y[m], hi_y[m] = flo_y[m], fhi_y[m]

    kw = dict(smooth_kw or {})
    if method == "l1" and p.path_stiffness != 1.0:
        for k_, v_ in (("w1", 0.25), ("w2", 0.04), ("w3", 0.004)):
            kw.setdefault(k_, v_ * p.path_stiffness)
    if method == "l1":
        cx = smooth("l1", tx / H, fps, lo_x / H, hi_x / H, **kw) * H
        cy = smooth("l1", ty / H, fps, lo_y / H, hi_y / H, **kw) * H
    else:
        cx = smooth(method, tx / H, fps, **kw) * H
        cy = smooth(method, ty / H, fps, **kw) * H
    cx = np.clip(cx, flo_x, fhi_x)
    cy = np.clip(cy, flo_y, fhi_y)
    padded = (w > W + 1) | (h > H + 1)

    # ---------------- tilt ----------------
    angle = tilt_env * p.tilt_deg
    zoom_for_tilt = np.ones(n)
    if p.tilt_deg > 0 and p.tilt_room == "zoom":
        k = _tilt_fit_scale(cx, cy, w, h, W, H, angle)
        k[padded] = 1.0
        k = np.maximum(k, p.tilt_max_zoom)
        # follow the tilt envelope smoothly but never sit above what's needed at any frame
        k = np.minimum(gaussian_filter1d(minimum_filter1d(k, win(0.1)), 0.03 * fps), k)
        w, h = w * k, h * k
        zoom_for_tilt = k
    if p.tilt_deg > 0 and p.tilt_room == "zoom":
        # room was made by zooming; only trim what the zoom cap couldn't cover
        angle = np.where(padded, angle, _max_tilt(cx, cy, w, h, W, H, angle))
    elif p.tilt_deg > 0:
        lim = np.abs(_max_tilt(cx, cy, w, h, W, H, np.full(n, p.tilt_deg)))
        lim[padded] = p.tilt_deg                     # padding is visible anyway: tilt freely
        lim = gaussian_filter1d(minimum_filter1d(lim, win(0.4)), 0.1 * fps)
        angle = np.clip(angle, -lim, lim)
        angle = np.where(padded, angle, _max_tilt(cx, cy, w, h, W, H, angle))

    return dict(
        t=t, cx=cx, cy=cy, w=w, h=h, angle=angle, out_w=ow, out_h=oh,
        subject=box, h_need=h_need, h_min_res=h_min_res, h_max=h_max, punches=punches,
        res_limited=float(np.mean(h <= h_min_res + 1)), infeasible=float(np.mean(bad_x | bad_y)),
        frame_limited=float(np.mean(h >= h_max - 1)), padded=float(np.mean(padded)),
        tilt_zoom=float(1 - zoom_for_tilt.min()), energy_n=en_n,
        preset=asdict(p), method=method, aspect=aspect, max_upscale=max_upscale, overflow=overflow,
        zoom=zoom if p.zoom_band is not None else None,
    )
