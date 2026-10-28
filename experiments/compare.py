#!/usr/bin/env python
"""Smoothing x preset x aspect grid over all samples -> results/metrics.csv (+ markdown tables)."""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vt import pipeline  # noqa: E402
from vt.metrics import evaluate  # noqa: E402
from vt.smoothing import METHODS  # noqa: E402

# (name, targets) - groups are run both as "everyone" (auto) and "follow one dancer" (designated)
RUNS = [("solo", "auto"), ("duo", "auto"), ("group3_a", "auto"), ("group3_a", "2"),
        ("group3_b", "auto"), ("group3_b", "2"), ("group3_c", "auto"), ("group3_c", "2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-upscale", type=float, default=None)
    ap.add_argument("--overflow", default="pad")
    ap.add_argument("--out", default="results/metrics.csv")
    a = ap.parse_args()
    rows = []
    for name, tg in RUNS:
        ctx = pipeline.prepare(f"samples/{name}.mp4")
        sig = pipeline.compute_signals(ctx, tg)
        for asp in ("9:16", "4:3"):
            for preset in ("calm", "normal", "dynamic", "dyn_score", "dyn_rank", "dyn_tier"):
                for m in METHODS:
                    t0 = time.time()
                    plan = pipeline.make_plan(ctx, sig, asp, preset, m, a.max_upscale, overflow=a.overflow)
                    r = dict(video=name, targets=tg, aspect=asp, preset=preset, method=m,
                             **evaluate(plan, ctx.info.fps), sec=round(time.time() - t0, 2))
                    r["zoom_range"] = f"{r['zoom_range'][0]}-{r['zoom_range'][1]}"
                    rows.append(r)
        print(name, tg, "done", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
