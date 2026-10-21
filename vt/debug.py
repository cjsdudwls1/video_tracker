"""Debug video: source with detections / identity ids / targets / crop box | rendered crop, plus a HUD
with motion energy, beats and zoom so the camera behaviour can be tuned by eye."""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import color
from .render import crop_arrays

PANEL_H = 960


def _rot_rect(cx, cy, w, h, angle):
    th = np.radians(angle)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return pts @ R.T + [cx, cy]


def make_overlay(ctx, sig, cj):
    info, d, ident = ctx.info, ctx.dets, ctx.ident
    W, H, fps = info.width, info.height, info.fps
    cx, cy, w, h, ang = crop_arrays(cj, W, H)
    sf = ctx.sample_frames
    rows_at = {}
    for r, f in enumerate(d["frame"]):
        rows_at.setdefault(int(f), []).append(r)
    st = sf / fps
    energy = sig["energy"]
    e_ref = np.percentile(energy, 90) + 1e-6
    beats = ctx.beats["times"]
    punches = np.array([p["t"] for p in cj["beats"]["punches"]])
    h_max = min(H, W / (cj["output"]["width"] / cj["output"]["height"]))
    sc = PANEL_H / H

    def overlay(idx, frame, out):
        t = idx / fps
        i = min(idx, len(cx) - 1)
        left = cv2.resize(frame, (int(W * sc) // 2 * 2, PANEL_H))
        s = int(np.searchsorted(sf, idx, side="right") - 1)
        s = max(s, 0)
        targets = set(sig["targets_at"](t))
        for r in rows_at.get(int(sf[s]), []):
            iid = int(ident[r])
            x1, y1, x2, y2 = (d["box"][r] * sc).astype(int)
            th = 3 if iid in targets else 1
            cv2.rectangle(left, (x1, y1), (x2, y2), color(iid), th)
            lbl = f"#{iid}/t{int(d['tid'][r])}"
            cv2.putText(left, lbl, (x1 + 2, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color(iid), 2)
            if iid in targets:
                for x, y, c in d["kpts"][r]:
                    if c > 0.3:
                        cv2.circle(left, (int(x * sc), int(y * sc)), 2, color(iid), -1)
        u = sig["union"][s]
        if not np.isnan(u[0]):
            x1, y1, x2, y2 = (u * sc).astype(int)
            cv2.rectangle(left, (x1, y1), (x2, y2), (255, 255, 255), 1)
        poly = (_rot_rect(cx[i], cy[i], w[i], h[i], ang[i]) * sc).astype(np.int32)
        cv2.polylines(left, [poly], True, (0, 255, 255), 2)
        cv2.drawMarker(left, (int(cx[i] * sc), int(cy[i] * sc)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

        # HUD
        e = float(np.interp(t, st, energy)) / e_ref
        beat = np.any(np.abs(beats - t) < 0.5 / fps + 0.02) if len(beats) else False
        punch = np.any(np.abs(punches - t) < 0.5 / fps + 0.02) if len(punches) else False
        y0 = 20
        cv2.rectangle(left, (0, 0), (left.shape[1], 96), (0, 0, 0), -1)
        cv2.putText(left, f"t={t:6.2f}s  {cj['params']['smoothing']}/{cj['params']['preset']['name']}  "
                          f"zoom={h_max / h[i]:.2f}x  tilt={ang[i]:+.1f}", (8, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(left, "energy", (8, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.rectangle(left, (80, y0 + 14), (80 + int(min(e, 1.5) * 120), y0 + 28), (0, 200, 255), -1)
        cv2.putText(left, "targets " + ",".join(map(str, sorted(targets))), (8, y0 + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if beat:
            cv2.circle(left, (left.shape[1] - 60, 40), 14, (0, 255, 0), -1)
        if punch:
            cv2.circle(left, (left.shape[1] - 25, 40), 14, (0, 0, 255), -1)
        right = cv2.resize(out, (int(out.shape[1] * PANEL_H / out.shape[0]) // 2 * 2, PANEL_H))
        return np.concatenate([left, right], 1)

    return overlay
