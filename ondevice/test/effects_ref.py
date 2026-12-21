#!/usr/bin/env python
"""Synthetic check of core/effects.js against vt/effects.apply (server code): a moving crop with
a subject box, punches / tilts / both at several strengths, one near the frame edge.
  python ondevice/test/effects_ref.py out/effects_ref.json && node ondevice/test/effects_compare.mjs out/effects_ref.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from vt import effects  # noqa: E402

W, H, fps, n = 1920, 1080, 30.0, 300
t = np.arange(n) / fps
cx = 960 + 500 * np.sin(t / 3)            # reaches near the right edge
cy = 540 + 60 * np.cos(t / 2)
h = 700 + 150 * np.sin(t / 4)
w = h * 9 / 16
sub_w, sub_h = 0.45 * w, 0.7 * h
subject = np.stack([cx - sub_w / 2 + 20 * np.sin(t), cy - sub_h / 2, cx + sub_w / 2 + 20 * np.sin(t), cy + sub_h / 2], 1)
cj = {
    "source": {"width": W, "height": H},
    "frames": [dict(t=float(t[i]), cx=float(cx[i] / W), cy=float(cy[i] / H), w=float(w[i] / W), h=float(h[i] / H), angle=0.0) for i in range(n)],
    "subject": (subject / [W, H, W, H]).tolist(),
}
fx = [dict(t=1.0, type="punch", strength="light", snap=False), dict(t=2.5, type="tilt", strength="mid", snap=False),
      dict(t=4.0, type="both", strength="strong", snap=False), dict(t=4.3, type="both", strength="mid", snap=False),
      dict(t=6.2, type="punch", strength="strong", snap=False), dict(t=8.0, type="both", strength="strong", snap=False)]
out = effects.apply(cj, fx)
ref = {
    "W": W, "H": H, "fps": fps, "table": effects.STRENGTH,
    "plan": {"cx": cx.tolist(), "cy": cy.tolist(), "w": w.tolist(), "h": h.tolist(), "subject": subject.T.tolist()},
    "effects": [dict(t=e["t"], type=e["type"], strength=e["strength"]) for e in fx],
    "out": {k: [f[k] * (W if k == "w" else H if k == "h" else 1) for f in out["frames"]] for k in ("w", "h", "angle")},
}
json.dump(ref, open(sys.argv[1], "w"))
print("wrote", sys.argv[1])
