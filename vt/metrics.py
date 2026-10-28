"""Objective numbers for comparing camera paths (subjective judgement still needed for zoom)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def evaluate(plan: dict, fps: float) -> dict:
    cx, cy, w, h = plan["cx"], plan["cy"], plan["w"], plan["h"]
    b = plan["subject"]
    # --- cut-off: fraction of subject box area outside the crop (angle ignored, it's <= 3 deg)
    ix1 = np.maximum(b[:, 0], cx - w / 2); ix2 = np.minimum(b[:, 2], cx + w / 2)
    iy1 = np.maximum(b[:, 1], cy - h / 2); iy2 = np.minimum(b[:, 3], cy + h / 2)
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1)
    outside = 1 - inter / area
    # --- jitter: high-frequency residual of the path (what the eye reads as shake), % of crop size
    sig = 0.2 * fps
    jx = np.sqrt(np.mean((cx - gaussian_filter1d(cx, sig)) ** 2)) / np.mean(w) * 100
    jy = np.sqrt(np.mean((cy - gaussian_filter1d(cy, sig)) ** 2)) / np.mean(h) * 100
    jz = np.sqrt(np.mean((h - gaussian_filter1d(h, sig)) ** 2)) / np.mean(h) * 100
    # --- acceleration RMS in crop-heights/s^2 (smoothness of pans)
    acc = np.hypot(np.gradient(np.gradient(cx)), np.gradient(np.gradient(cy))) * fps ** 2 / np.mean(h)
    # --- centring: offset of subject centre from crop centre, % of crop size
    bx = (b[:, 0] + b[:, 2]) / 2; by = (b[:, 1] + b[:, 3]) / 2
    cen = np.hypot((bx - cx) / w, (by - cy) / h) * 100
    cen_x = np.abs(bx - cx) / w * 100
    return dict(
        cut_mean_pct=round(float(outside.mean() * 100), 3),
        cut_frames_pct=round(float((outside > 0.02).mean() * 100), 2),   # frames with >2% of body cut
        jitter_pct=round(float(np.hypot(jx, jy)), 3),
        zoom_jitter_pct=round(float(jz), 3),
        accel_rms=round(float(np.sqrt(np.mean(acc ** 2))), 3),
        center_err_pct=round(float(cen.mean()), 2),
        center_err_p95=round(float(np.percentile(cen, 95)), 2),
        center_x_err_pct=round(float(cen_x.mean()), 2),       # horizontal only (vertical is often
        center_x_err_p95=round(float(np.percentile(cen_x, 95)), 2),  # frame-clamped at the floor)
        zoom_range=[round(float(np.percentile(h, 5) / plan["h_max"]), 3),
                    round(float(np.percentile(h, 95) / plan["h_max"]), 3)],
        res_limited_pct=round(plan["res_limited"] * 100, 1),
        n_punches=len(plan["punches"]),
        infeasible_pct=round(plan["infeasible"] * 100, 1),   # subject can't fit any crop (physics)
        padded_pct=round(plan["padded"] * 100, 1),           # crop extends past the frame (fill)
    )
