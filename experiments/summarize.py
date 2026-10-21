#!/usr/bin/env python
"""results/metrics.csv -> markdown tables (mean over runs where the targets physically fit)."""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/metrics.csv"
rows = [r for r in csv.DictReader(open(path)) if float(r["infeasible_pct"]) < 20]
K = ["cut_frames_pct", "cut_mean_pct", "jitter_pct", "accel_rms", "center_x_err_pct", "center_x_err_p95"]


def table(group_key, filt, title):
    g = defaultdict(list)
    for r in rows:
        if filt(r):
            g[r[group_key]].append(r)
    print(f"\n#### {title}  (n={len(next(iter(g.values())))} runs each)\n")
    print("| " + group_key + " | " + " | ".join(K) + " | worst cut_frames |")
    print("|" + "---|" * (len(K) + 2))
    for k, rs in g.items():
        vals = [sum(float(r[c]) for r in rs) / len(rs) for c in K]
        print(f"| {k} | " + " | ".join(f"{v:.3f}" for v in vals) +
              f" | {max(float(r['cut_frames_pct']) for r in rs):.2f} |")


for asp in ("9:16", "4:3"):
    table("method", lambda r, a=asp: r["aspect"] == a and r["preset"] == "normal", f"smoothing, {asp}, preset=normal")
table("preset", lambda r: r["aspect"] == "9:16" and r["method"] == "l1", "presets, 9:16, smoothing=l1")
g = defaultdict(list)
for r in rows:
    if r["aspect"] == "9:16" and r["method"] == "l1":
        g[r["preset"]].append(r)
print("\n| preset | punches/run | zoom range (crop h / max) | zoom_jitter |\n|---|---|---|---|")
for k, rs in g.items():
    print(f"| {k} | {sum(int(r['n_punches']) for r in rs) / len(rs):.1f} | "
          f"{', '.join(r['zoom_range'] for r in rs[:3])} … | "
          f"{sum(float(r['zoom_jitter_pct']) for r in rs) / len(rs):.3f} |")
