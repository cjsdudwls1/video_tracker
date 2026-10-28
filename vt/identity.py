"""Offline identity resolution on top of tracker output.

The tracker (BoT-SORT) gives short-term track ids that break on occlusion and can swap
when dancers cross. Because we have the whole video, we fix that offline:

  1. split   - cut a tracklet where its clothing colour suddenly changes (= tracker swapped people)
  2. calibrate - per video, learn a similarity threshold from "same tracklet" vs
                 "two people visible at the same time" pairs (those are guaranteed different)
  3. stitch  - greedily chain tracklets that don't overlap in time, are close enough in space
               for the gap, and look alike -> identity ids
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .appearance import normalize_mean

CLEAN_OCC = 0.3       # detections overlapping others more than this give polluted colour features
SPLIT_WIN = 8         # samples per side for change-point test (~0.8 s at 10 fps)


@dataclass
class Tracklet:
    rows: np.ndarray            # indices into dets arrays, sorted by frame
    tids: set = field(default_factory=set)
    feat: np.ndarray | None = None
    n_clean: int = 0

    def finalize(self, dets):
        occ = dets["occ"][self.rows]
        clean = self.rows[occ < CLEAN_OCC]
        use = clean if len(clean) >= 2 else self.rows
        self.feat = normalize_mean(dets["feat"][use])
        self.n_clean = len(clean)
        return self


def _clean_feats(dets, rows):
    rows = rows[dets["occ"][rows] < CLEAN_OCC]
    return rows, dets["feat"][rows]


def _tracklets_from_tids(dets) -> list[Tracklet]:
    out = []
    for tid in np.unique(dets["tid"]):
        if tid < 0:
            continue
        rows = np.where(dets["tid"] == tid)[0]
        rows = rows[np.argsort(dets["frame"][rows], kind="stable")]
        out.append(Tracklet(rows, {int(tid)}).finalize(dets))
    return out


def _window_means(dets, tracklets, win=SPLIT_WIN):
    """Mean clean descriptor per (tracklet, time bucket of `win` samples)."""
    step = int(dets["step"])
    out = {}
    for k, tr in enumerate(tracklets):
        rows, f = _clean_feats(dets, tr.rows)
        if not len(rows):
            continue
        bucket = dets["frame"][rows] // (step * win)
        for b in np.unique(bucket):
            m = bucket == b
            if m.sum() >= win // 2:
                out[(k, int(b))] = normalize_mean(f[m])
    return out


def calibrate(dets, tracklets) -> dict:
    """Same-person vs different-person similarity of ~1 s window descriptors.
    'different' pairs = two tracklets visible in the same time bucket (guaranteed different people)."""
    wm = _window_means(dets, tracklets)
    keys = list(wm)
    same, diff = [], []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] == b[0]:
                same.append(float(wm[a] @ wm[b]))
            elif a[1] == b[1]:
                diff.append(float(wm[a] @ wm[b]))
    same_lo = float(np.percentile(same, 5)) if len(same) >= 10 else 0.75
    diff_hi = float(np.percentile(diff, 95)) if len(diff) >= 5 else 0.65
    thr = float(np.clip((same_lo + diff_hi) / 2, 0.55, 0.85))
    return dict(threshold=round(thr, 3), same_p5=round(same_lo, 3), diff_p95=round(diff_hi, 3),
                n_same=len(same), n_diff=len(diff), separable=bool(same_lo > diff_hi))


def split_on_swap(dets, tracklets, thr) -> tuple[list[Tracklet], list[dict]]:
    """Cut a tracklet at t if (a) its colour before/after t disagree (< thr) AND
    (b) what comes after looks more like another person visible around t than like itself
    -> the classic crossing swap. Appearance drift alone (turning around) does not trigger (b)."""
    out, events = [], []
    stack = list(tracklets)
    while stack:
        tr = stack.pop()
        rows, f = _clean_feats(dets, tr.rows)
        if len(rows) < 2 * SPLIT_WIN + 2:
            out.append(tr)
            continue
        frames = dets["frame"][rows]
        best = None
        for i in range(SPLIT_WIN, len(rows) - SPLIT_WIN):
            before = normalize_mean(f[i - SPLIT_WIN:i])
            after = normalize_mean(f[i:i + SPLIT_WIN])
            s_own = float(before @ after)
            if s_own >= thr:
                continue
            lo, hi = frames[i - SPLIT_WIN], frames[i + SPLIT_WIN - 1]
            s_other = 0.0
            for other in tracklets + out + stack:
                if other is tr or other.tids & tr.tids:
                    continue
                orows, of = _clean_feats(dets, other.rows)
                m = (dets["frame"][orows] >= lo) & (dets["frame"][orows] < frames[i])
                if m.sum() >= 2:
                    s_other = max(s_other, float(normalize_mean(of[m]) @ after))
            score = s_other - s_own
            if score > 0.02 and (best is None or score > best[0]):
                best = (score, i, s_own, s_other)
        if best is None:
            out.append(tr)
            continue
        _, i, s_own, s_other = best
        cut = frames[i]
        a = tr.rows[dets["frame"][tr.rows] < cut]
        b = tr.rows[dets["frame"][tr.rows] >= cut]
        if len(a) < 3 or len(b) < 3:
            out.append(tr)
            continue
        events.append(dict(t=round(float(dets["t"][rows[i]]), 2), tids=sorted(tr.tids),
                           sim_self=round(s_own, 3), sim_other=round(s_other, 3)))
        stack.append(Tracklet(a, set(tr.tids)).finalize(dets))
        stack.append(Tracklet(b, set(tr.tids)).finalize(dets))
    return out, events


def _center_h(dets, row):
    x1, y1, x2, y2 = dets["box"][row]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), y2 - y1


DUP_MAX_S = 1.5      # a new track overlapping an old one this long ...
DUP_IOU = 0.4        # ... with boxes this similar is the same person detected twice


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def _duplicate_overlap(dets, last, tr):
    """Mean IoU over the frames where `last` and `tr` overlap, if the overlap is short (else None).
    Happens when the detector fires twice on one person (e.g. one box with the arm, one without)
    and the tracker hands the person over to the new box."""
    fa = {int(dets["frame"][r]): r for r in last.rows}
    pairs = [(fa[int(dets["frame"][r])], r) for r in tr.rows if int(dets["frame"][r]) in fa]
    if not pairs:
        return None
    span = dets["t"][pairs[-1][1]] - dets["t"][pairs[0][1]]
    if span > DUP_MAX_S or dets["t"][last.rows[-1]] > dets["t"][pairs[-1][1]] + 0.2:
        return None     # long overlap, or the old track keeps going on its own -> two people
    return float(np.mean([_box_iou(dets["box"][a], dets["box"][b]) for a, b in pairs]))


def stitch(dets, tracklets, thr, max_gap_s=8.0) -> list[list[Tracklet]]:
    tracklets = sorted(tracklets, key=lambda tr: dets["frame"][tr.rows[0]])
    idents: list[list[Tracklet]] = []
    for tr in tracklets:
        t0 = dets["t"][tr.rows[0]]
        c0, h0 = _center_h(dets, tr.rows[0])
        best, best_s = None, thr
        for k, ident in enumerate(idents):
            last = ident[-1]
            t_end = dets["t"][last.rows[-1]]
            # an identity can't be in two places at once: no temporal overlap with any of its pieces,
            # except a short hand-over between duplicate boxes of the same person
            if t_end >= t0:
                iou = _duplicate_overlap(dets, last, tr)
                if iou is None or iou < DUP_IOU:
                    continue
            gap = max(0.0, t0 - t_end)
            if gap > max_gap_s:
                continue
            c1, h1 = _center_h(dets, last.rows[-1])
            h = max(h0, h1, 1.0)
            if np.linalg.norm(c0 - c1) / h > 0.6 + 1.5 * gap:   # heights travelled
                continue
            feats = np.stack([p.feat * max(len(p.rows), 1) for p in ident[-3:]])
            s = float(normalize_mean(feats) @ tr.feat)
            if s > best_s:
                best, best_s = k, s
        if best is None:
            idents.append([tr])
        else:
            idents[best].append(tr)
    return idents


@dataclass
class Identity:
    id: int
    rows: np.ndarray
    tids: list
    n_pieces: int
    presence: float           # fraction of sampled frames where visible
    median_h: float
    t_first: float
    t_last: float
    feat: np.ndarray
    rep_row: int              # good-looking detection for the gallery

    def summary(self):
        return dict(id=self.id, tids=self.tids, n_pieces=self.n_pieces, presence=round(self.presence, 3),
                    median_h=round(self.median_h, 1), t_first=round(self.t_first, 2),
                    t_last=round(self.t_last, 2))


def resolve(dets, n_sample_frames: int) -> tuple[np.ndarray, list[Identity], dict]:
    """Returns ident[row] (-1 = none), identities sorted by id, and a report dict."""
    base = _tracklets_from_tids(dets)
    cal = calibrate(dets, base)
    pieces, splits = split_on_swap(dets, base, cal["threshold"])
    groups = stitch(dets, pieces, cal["threshold"])

    # number identities by first appearance, left to right
    def key(g):
        r0 = min(p.rows[0] for p in g)
        return (round(float(dets["t"][r0]), 1), float(dets["box"][r0][0]))
    groups.sort(key=key)

    ident = -np.ones(len(dets["frame"]), np.int32)
    out = []
    for i, g in enumerate(groups, start=1):
        rows = np.sort(np.concatenate([p.rows for p in g]))
        # duplicate hand-over: keep the more confident detection per frame
        fr = dets["frame"][rows]
        if len(np.unique(fr)) < len(fr):
            order = rows[np.lexsort((-dets["conf"][rows], fr))]
            _, first = np.unique(dets["frame"][order], return_index=True)
            rows = np.sort(order[first])
        ident[rows] = i
        h = dets["box"][rows, 3] - dets["box"][rows, 1]
        score = h * dets["conf"][rows] * (dets["occ"][rows] < CLEAN_OCC)
        feats = np.stack([p.feat * len(p.rows) for p in g])
        out.append(Identity(
            id=i, rows=rows, tids=sorted({t for p in g for t in p.tids}), n_pieces=len(g),
            presence=len(np.unique(dets["frame"][rows])) / max(n_sample_frames, 1),
            median_h=float(np.median(h)), t_first=float(dets["t"][rows[0]]),
            t_last=float(dets["t"][rows[-1]]), feat=normalize_mean(feats),
            rep_row=int(rows[np.argmax(score)])))
    report = dict(calibration=cal, n_tracker_ids=len(base), n_pieces=len(pieces),
                  n_identities=len(out), splits=splits,
                  stitches=sum(max(0, len(g) - 1) for g in groups))
    return ident, out, report


def auto_targets(identities: list[Identity], min_presence=0.25, rel_height=0.55) -> list[int]:
    """Main dancers: visible for a good part of the video and about as tall as the tallest one.
    Excludes people sitting/standing in the back and spurious short tracks."""
    cand = [i for i in identities if i.presence >= min_presence]
    if not cand:
        cand = sorted(identities, key=lambda i: -i.presence)[:1]
    hmax = max(i.median_h for i in cand)
    return [i.id for i in cand if i.median_h >= rel_height * hmax]
