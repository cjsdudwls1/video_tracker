"""Glue between the stages; analyze.py / experiments call into here."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

from . import camera, identity, signals
from .detect import load_or_run
from .video import VideoInfo, probe, read_frame

JSON_VERSION = 1


@dataclass
class Context:
    info: VideoInfo
    out_dir: str
    dets: dict
    ident: np.ndarray
    identities: list
    id_report: dict
    beats: dict

    @property
    def sample_frames(self):
        return self.dets["sample_frames"]


def prepare(video, out_dir=None, model="yolo11s-pose.pt", analysis_fps=10.0, log=print) -> Context:
    info = probe(video)
    out_dir = out_dir or os.path.join("out", os.path.splitext(os.path.basename(video))[0])
    os.makedirs(out_dir, exist_ok=True)
    dets = load_or_run(info, os.path.join(out_dir, "dets.npz"), model_name=model,
                       target_fps=analysis_fps, log=log)
    ident, ids, rep = identity.resolve(dets, len(dets["sample_frames"]))
    bpath = os.path.join(out_dir, "beats.npz")
    if os.path.exists(bpath):
        z = np.load(bpath)
        beats = {k: z[k] for k in z.files}
        beats["tempo"] = float(beats["tempo"])
    else:
        beats = signals.music_beats(video) if info.has_audio else \
            dict(tempo=0.0, times=np.zeros(0), strength=np.zeros(0), onset_t=np.zeros(0), onset_env=np.zeros(0))
        np.savez(bpath, **beats)
    return Context(info, out_dir, dets, ident, ids, rep, beats)


def parse_reassign(specs):
    """['12.5=4,5', '30=2'] -> [(12.5, [4,5]), (30.0, [2])]"""
    out = []
    for s in specs or []:
        t, ids = s.split("=")
        out.append((float(t), [int(x) for x in ids.split(",") if x]))
    return sorted(out)


def make_targets_at(ctx: Context, targets="auto", reassign=None):
    base = identity.auto_targets(ctx.identities) if targets in (None, "auto") else \
        [int(x) for x in str(targets).split(",")]
    sched = [(-1e9, base)] + parse_reassign(reassign)

    def targets_at(t):
        cur = base
        for ts, ids in sched:
            if t >= ts:
                cur = ids
        return cur
    return targets_at, base, [ts for ts, _ in sched[1:]]


def compute_signals(ctx: Context, targets="auto", reassign=None):
    targets_at, base, switches = make_targets_at(ctx, targets, reassign)
    sf, fps = ctx.sample_frames, ctx.info.fps
    union, per = signals.target_boxes(ctx.dets, ctx.ident, targets_at, sf, fps)
    energy = signals.motion_energy(ctx.dets, ctx.ident, targets_at, sf, fps)
    travel = signals.travel_speed(union, sf / fps)
    return dict(targets_at=targets_at, targets=base, switch_times=switches, union=union,
                energy=energy, travel=travel)


def make_plan(ctx: Context, sig: dict, aspect="9:16", preset="normal", method="l1", max_upscale=None,
              out_h=None, smooth_kw=None, overflow="pad", zoom=None):
    return camera.plan(ctx.info, ctx.sample_frames, sig["union"], sig["energy"], sig["travel"], ctx.beats,
                       aspect=aspect, preset=preset, method=method, max_upscale=max_upscale, out_h=out_h,
                       switch_times=sig["switch_times"], smooth_kw=smooth_kw,
                       overflow=overflow, zoom=zoom)


def crop_json(ctx: Context, sig: dict, plan: dict) -> dict:
    """Renderer contract. Coordinates are normalised to the source *display* frame so the same file
    can drive a 4K render even if analysis ran on a 720p proxy."""
    W, H = ctx.info.width, ctx.info.height
    frames = [dict(t=round(float(t), 4), cx=round(float(cx / W), 5), cy=round(float(cy / H), 5),
                   w=round(float(w / W), 5), h=round(float(h / H), 5), angle=round(float(a), 3))
              for t, cx, cy, w, h, a in zip(plan["t"], plan["cx"], plan["cy"], plan["w"], plan["h"],
                                            plan["angle"])]
    return dict(
        version=JSON_VERSION,
        source=dict(file=os.path.basename(ctx.info.path), **ctx.info.to_dict()),
        aspect=plan["aspect"],
        output=dict(width=plan["out_w"], height=plan["out_h"]),
        coords="normalized: cx,w / source.width ; cy,h / source.height ; angle in degrees (ccw)",
        params=dict(preset=plan["preset"], smoothing=plan["method"], max_upscale=plan["max_upscale"],
                    overflow=plan["overflow"], zoom=plan["zoom"],
                    targets=sig["targets"], reassign_times=sig["switch_times"]),
        beats=dict(tempo=round(ctx.beats["tempo"], 1), punches=plan["punches"],
                   markers=beat_markers(ctx, plan)),
        # target union box per frame (normalised x1,y1,x2,y2) - lets later stages (effects, UI)
        # know where the people are without re-running analysis
        subject=[[round(float(b[0] / W), 4), round(float(b[1] / H), 4), round(float(b[2] / W), 4),
                  round(float(b[3] / H), 4)] for b in plan["subject"]],
        frames=frames,
    )


def beat_markers(ctx: Context, plan: dict) -> list:
    """Every detected beat as a candidate effect position (like VLLO beat markers).
    tier 3 = top 10% (beat strength x dance energy), 2 = top 25%, 1 = top 55%, 0 = rest."""
    times, scores, rank = camera.beat_scores(ctx.beats, ctx.sample_frames / ctx.info.fps, plan["energy_n"])
    tiers = np.select([rank >= 0.9, rank >= 0.75, rank >= 0.45], [3, 2, 1], 0)
    return [dict(t=round(float(t), 3), rank=round(float(r), 3), tier=int(k))
            for t, r, k in zip(times, rank, tiers)]


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))


# ---------------------------------------------------------------- gallery for picking targets
PALETTE = [(66, 135, 245), (245, 87, 66), (66, 245, 135), (245, 215, 66), (200, 66, 245),
           (66, 230, 245), (245, 66, 180), (150, 150, 150), (120, 200, 60), (255, 140, 0)]


def color(iid):
    return PALETTE[(iid - 1) % len(PALETTE)]


def id_gallery(ctx: Context, path: str, at_t: float | None = None):
    """Overview frame with identity ids + one thumbnail per identity -> pick targets from this."""
    d, ident = ctx.dets, ctx.ident
    ids = [i for i in ctx.identities if i.presence >= 0.03]
    if at_t is None:   # sampled frame with most identities visible, earliest wins
        frames = d["frame"]
        shown = {i.id for i in ids}
        counts = {f: len(set(ident[frames == f]) & shown) for f in np.unique(frames)}
        fidx = max(counts, key=lambda f: (counts[f], -f))
    else:
        fidx = int(d["sample_frames"][np.argmin(np.abs(d["sample_frames"] / ctx.info.fps - at_t))])
    img = read_frame(ctx.info.path, int(fidx))
    sc = 960 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=sc, fy=sc)
    for r in np.where(d["frame"] == fidx)[0]:
        iid = int(ident[r])
        if iid not in {i.id for i in ids}:
            continue
        x1, y1, x2, y2 = (d["box"][r] * sc).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color(iid), 3)
        cv2.putText(img, str(iid), (x1 + 4, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(img, str(iid), (x1 + 4, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color(iid), 3)
    cv2.putText(img, f"t={fidx / ctx.info.fps:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    th = 240
    thumbs = []
    for i in ids:
        r = i.rep_row
        fr = read_frame(ctx.info.path, int(d["frame"][r]))
        x1, y1, x2, y2 = d["box"][r].astype(int)
        crop = fr[max(0, y1):y2, max(0, x1):x2]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * th / max(crop.shape[0], 1))), th))
        crop = cv2.copyMakeBorder(crop, 40, 4, 4, 4, cv2.BORDER_CONSTANT, value=color(i.id))
        cv2.putText(crop, f"#{i.id} {i.presence * 100:.0f}%", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 2)
        thumbs.append(crop)
    if thumbs:
        strip = np.concatenate([cv2.resize(t_, (int(t_.shape[1]), th + 44)) for t_ in thumbs], 1)
        if strip.shape[1] > img.shape[1]:
            s2 = img.shape[1] / strip.shape[1]
            strip = cv2.resize(strip, None, fx=s2, fy=s2)
        pad = np.zeros((strip.shape[0], img.shape[1], 3), np.uint8)
        pad[:, :strip.shape[1]] = strip
        img = np.concatenate([img, pad], 0)
    cv2.imwrite(path, img)
    return path


def id_timeline(ctx: Context, path: str, every_s: float = 2.0, th: int = 110):
    """One row per identity, a thumbnail every `every_s` seconds -> spot ID swaps at a glance
    (a row that changes person = swap; use --reassign or --targets per segment to fix)."""
    d, ident, fps = ctx.dets, ctx.ident, ctx.info.fps
    ids = [i for i in ctx.identities if i.presence >= 0.1]
    times = np.arange(0, ctx.info.duration, every_s)
    sf = d["sample_frames"]
    need = {}
    for ti in times:
        f = int(sf[np.argmin(np.abs(sf / fps - ti))])
        need[f] = ti
    cap = cv2.VideoCapture(ctx.info.path)
    frames = {}
    for f in sorted(need):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if ok:
            frames[f] = fr
    cap.release()
    tw = int(th * 0.55)
    rows = []
    for i in ids:
        cells = []
        for f in sorted(need):
            cell = np.full((th, tw, 3), 30, np.uint8)
            r = np.where((d["frame"] == f) & (ident == i.id))[0]
            if len(r) and f in frames:
                x1, y1, x2, y2 = d["box"][r[0]].astype(int)
                c = frames[f][max(0, y1):y2, max(0, x1):x2]
                if c.size:
                    s = min(th / c.shape[0], tw / c.shape[1])
                    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
                    cell[:c.shape[0], :c.shape[1]] = c
            cv2.rectangle(cell, (0, 0), (tw - 1, th - 1), color(i.id), 2)
            cells.append(cell)
        lab = np.full((th, 50, 3), 0, np.uint8)
        cv2.putText(lab, f"#{i.id}", (2, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color(i.id), 2)
        rows.append(np.concatenate([lab] + cells, 1))
    hdr = np.zeros((22, rows[0].shape[1], 3), np.uint8)
    for k, f in enumerate(sorted(need)):
        if k % 2 == 0:
            cv2.putText(hdr, f"{need[f]:.0f}s", (50 + k * tw + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1)
    img = np.concatenate([hdr] + rows, 0)
    cv2.imwrite(path, img)
    return path


def zoom_preview(ctx: Context, sig: dict, aspect: str, path: str, zooms=None, th: int = 480):
    """Stand-in for 'pinch to set the zoom': the same frame cropped at several zoom values.
    Pick one and pass it as --zoom (1.0 = widest crop of this aspect inside the frame)."""
    from .render import warp
    W, H = ctx.info.width, ctx.info.height
    a = camera.parse_aspect(aspect)
    union = sig["union"]
    auto = camera.auto_zoom(union, aspect, W, H)
    zooms = zooms or sorted({round(auto * f, 2) for f in (0.7, 0.85, 1.0, 1.15, 1.3)} | {1.0})
    ok = np.where(~np.isnan(union[:, 0]))[0]
    if not len(ok):
        return None, auto
    # a representative frame: the one whose union size is closest to the median
    sz = (union[ok, 3] - union[ok, 1])
    s = ok[np.argmin(np.abs(sz - np.median(sz)))]
    fidx = int(ctx.sample_frames[s])
    frame = read_frame(ctx.info.path, fidx)
    cx, cy = (union[s, 0] + union[s, 2]) / 2, (union[s, 1] + union[s, 3]) / 2
    tw = int(th * a) // 2 * 2
    tiles = []
    h_max = min(H, W / a)
    for z in zooms:
        h = h_max / z
        w = h * a
        x = np.clip(cx, min(w / 2, W - w / 2), max(w / 2, W - w / 2))
        y = np.clip(cy, min(h / 2, H - h / 2), max(h / 2, H - h / 2))
        tile = warp(frame, x, y, h, 0.0, tw, th)
        lbl = f"{z:.2f}x" + (" auto" if abs(z - auto) < 1e-6 else "")
        cv2.putText(tile, lbl, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(tile, lbl, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                                        value=(0, 200, 255) if "auto" in lbl else (40, 40, 40)))
    cv2.imwrite(path, np.concatenate(tiles, 1))
    return path, auto
