"""Per-time signals that drive the virtual camera: subject box, motion energy, travel, music beats."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .video import load_audio

KP_CONF = 0.3


def _interp_nan(t, y):
    """Linear interpolation over NaNs, edge values held."""
    y = np.asarray(y, float).copy()
    ok = ~np.isnan(y)
    if ok.sum() == 0:
        return y
    return np.interp(t, t[ok], y[ok])


def target_boxes(dets, ident, targets_at, sample_frames, fps, hold_s=1.5):
    """Union box of the target identities on every sampled frame.

    targets_at(t) -> list of identity ids to frame at time t (supports manual re-assignment).
    A target that is briefly missing (occlusion) keeps an interpolated box for up to `hold_s`
    so the framing doesn't jump to the remaining dancers and back.
    Returns (boxes [S,4] with NaN where nobody is visible, per-identity box dict).
    """
    S = len(sample_frames)
    ts = sample_frames / fps
    pos = {f: i for i, f in enumerate(sample_frames)}
    all_ids = sorted({i for t in ts for i in targets_at(t)})
    per = {}
    for iid in all_ids:
        b = np.full((S, 4), np.nan)
        rows = np.where(ident == iid)[0]
        for r in rows:
            b[pos[int(dets["frame"][r])]] = dets["box"][r]
        seen = ~np.isnan(b[:, 0])
        if seen.sum() == 0:
            per[iid] = b
            continue
        filled = np.stack([_interp_nan(ts, b[:, k]) for k in range(4)], 1)
        # only fill gaps that are short and bounded on both sides
        idx = np.where(seen)[0]
        keep = seen.copy()
        for a, c in zip(idx[:-1], idx[1:]):
            if c - a > 1 and ts[c] - ts[a] <= hold_s:
                keep[a + 1:c] = True
        filled[~keep] = np.nan
        # 3-tap median per coordinate kills single-sample detector glitches
        for k in range(4):
            col = filled[:, k]
            m = ~np.isnan(col)
            if m.sum() >= 3:
                col[m] = median_filter(col[m], size=3, mode="nearest")
        per[iid] = filled
    union = np.full((S, 4), np.nan)
    for s in range(S):
        bs = [per[i][s] for i in targets_at(ts[s]) if i in per and not np.isnan(per[i][s, 0])]
        if bs:
            bs = np.array(bs)
            union[s] = [bs[:, 0].min(), bs[:, 1].min(), bs[:, 2].max(), bs[:, 3].max()]
    return union, per


def motion_energy(dets, ident, targets_at, sample_frames, fps):
    """Mean keypoint speed of the targets in body-heights per second (pose-normalised)."""
    S = len(sample_frames)
    ts = sample_frames / fps
    pos = {f: i for i, f in enumerate(sample_frames)}
    e = np.full(S, np.nan)
    acc = [[] for _ in range(S)]
    for iid in sorted({i for t in ts for i in targets_at(t)}):
        rows = np.where(ident == iid)[0]
        rows = rows[np.argsort(dets["frame"][rows])]
        for r0, r1 in zip(rows[:-1], rows[1:]):
            s0, s1 = pos[int(dets["frame"][r0])], pos[int(dets["frame"][r1])]
            if s1 - s0 != 1 or iid not in targets_at(ts[s1]):
                continue
            k0, k1 = dets["kpts"][r0], dets["kpts"][r1]
            ok = (k0[:, 2] > KP_CONF) & (k1[:, 2] > KP_CONF)
            if ok.sum() < 4:
                continue
            h = max(dets["box"][r1, 3] - dets["box"][r1, 1], 1.0)
            v = np.linalg.norm(k1[ok, :2] - k0[ok, :2], axis=1) / h / (ts[s1] - ts[s0])
            acc[s1].append(float(np.mean(v)))
    for s in range(S):
        if acc[s]:
            e[s] = np.mean(acc[s])
    return _interp_nan(ts, e) if np.any(~np.isnan(e)) else np.zeros(S)


def travel_speed(union, ts):
    """Speed of the framing centre in subject-heights per second (how much people move around)."""
    cx = _interp_nan(ts, (union[:, 0] + union[:, 2]) / 2)
    cy = _interp_nan(ts, (union[:, 1] + union[:, 3]) / 2)
    h = _interp_nan(ts, union[:, 3] - union[:, 1])
    dt = np.gradient(ts)
    v = np.hypot(np.gradient(cx), np.gradient(cy)) / np.maximum(h, 1) / dt
    # width change also counts (people spreading apart / gathering)
    w = _interp_nan(ts, union[:, 2] - union[:, 0])
    v = v + 0.5 * np.abs(np.gradient(w)) / np.maximum(h, 1) / dt
    return gaussian_filter1d(v, sigma=max(1, 0.4 / np.median(dt)))


def music_beats(path, sr=22050):
    """librosa beat tracking. Returns dict(tempo, times, strength[0..1], onset_t, onset_env)."""
    import librosa

    y = load_audio(path, sr)
    if len(y) < sr:
        return dict(tempo=0.0, times=np.zeros(0), strength=np.zeros(0), onset_t=np.zeros(0),
                    onset_env=np.zeros(0))
    hop = 512
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    # strength = peak onset strength within +-50 ms of the beat, robust-normalised
    on_t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=hop)
    ref = np.percentile(env, 98) + 1e-9
    strength = np.array([env[(on_t >= b - 0.05) & (on_t <= b + 0.05)].max(initial=0) for b in times]) / ref
    return dict(tempo=tempo, times=times, strength=np.clip(strength, 0, 1.5),
                onset_t=on_t, onset_env=env / ref)
