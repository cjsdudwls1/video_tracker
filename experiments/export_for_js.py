#!/usr/bin/env python
"""Dump Python pipeline inputs/outputs to JSON so ondevice/test/compare.mjs can check the JS port.
  python experiments/export_for_js.py duo  -> out/js_ref/duo.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vt import camera, identity, pipeline  # noqa: E402

v = sys.argv[1]
ctx = pipeline.prepare(f"samples/{v}.mp4", log=lambda *_: None)
sig = pipeline.compute_signals(ctx)
d = ctx.dets
W, H, fps = ctx.info.width, ctx.info.height, ctx.info.fps
r4 = lambda a: np.round(np.asarray(a, float), 4).tolist()
out = dict(
    info=dict(W=W, H=H, fps=fps, n=ctx.info.n_frames), step=int(d["step"]),
    sample_frames=d["sample_frames"].tolist(),
    dets=[dict(frame=int(d["frame"][i]), t=float(d["t"][i]), tid=int(d["tid"][i]), box=r4(d["box"][i]),
               conf=float(d["conf"][i]), kpts=r4(d["kpts"][i].ravel()), feat=r4(d["feat"][i]), occ=float(d["occ"][i]))
          for i in range(len(d["frame"]))],
    py=dict(ident=ctx.ident.tolist(), targets=sig["targets"],
            identities=[dict(id=i.id, presence=i.presence, median_h=i.median_h) for i in ctx.identities],
            calibration=ctx.id_report["calibration"],
            union=[r4(np.nan_to_num(sig["union"][:, k], nan=-1e9)) for k in range(4)],
            travel=r4(sig["travel"]), plans={}),
)
for asp in ("9:16", "4:3"):
    zoom = camera.auto_zoom(sig["union"], asp, W, H)
    for dr in ("low", "mid", "high"):
        p = pipeline.make_plan(ctx, sig, asp, dr, "l1", zoom=zoom)
        out["py"]["plans"][f"{asp} {dr}"] = dict(zoom=zoom, cx=r4(p["cx"]), cy=r4(p["cy"]), h=r4(p["h"]))
os.makedirs("out/js_ref", exist_ok=True)
with open(f"out/js_ref/{v}.json", "w") as f:
    json.dump(out, f)
print("wrote", f"out/js_ref/{v}.json", len(out["dets"]), "dets")
