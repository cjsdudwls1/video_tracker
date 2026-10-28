#!/usr/bin/env python
"""Write crop JSONs for the comparison videos into out/<video>/cmp/."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vt import pipeline  # noqa: E402

RUNS = [("solo", "auto"), ("duo", "auto"), ("group3_a", "auto"), ("group3_b", "auto"), ("group3_c", "auto"),
        ("group3_b", "2"), ("group3_c", "2")]
MAX_UP = float(os.environ["MAX_UPSCALE"]) if os.environ.get("MAX_UPSCALE") else None
PRESETS = ("calm", "normal", "dynamic", "dyn_score", "dyn_rank", "dyn_tier")

for name, tg in RUNS:
    ctx = pipeline.prepare(f"samples/{name}.mp4")
    sig = pipeline.compute_signals(ctx, tg)
    d = os.path.join(ctx.out_dir, "cmp")
    os.makedirs(d, exist_ok=True)
    for asp in ("9:16", "4:3"):
        for preset in PRESETS:
            for m in ("raw", "one_euro", "kalman", "deadzone", "l1"):
                if preset != "normal" and m != "l1":
                    continue
                plan = pipeline.make_plan(ctx, sig, asp, preset, m, MAX_UP)
                tag = f"{'all' if tg == 'auto' else 'id' + tg}_{asp.replace(':', 'x')}_{preset}_{m}"
                pipeline.save_json(pipeline.crop_json(ctx, sig, plan), os.path.join(d, tag + ".json"))
    print(name, tg, flush=True)
