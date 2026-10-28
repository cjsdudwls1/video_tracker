#!/usr/bin/env python
"""Video -> crop keyframes JSON (one per aspect).

  python analyze.py samples/duo.mp4                         # auto targets, 9:16 + 4:3, drafts low/mid/high
  python effects.py out/duo/crop_9x16_mid_l1.json --list    # then add effects where you want them
  python analyze.py samples/group3_a.mp4 --list-ids         # writes out/<name>/ids.jpg, pick ids
  python analyze.py samples/group3_a.mp4 --targets 2        # follow identity #2 only
  python analyze.py samples/group3_a.mp4 --targets 2 --reassign 31.5=3   # from 31.5 s follow #3
"""
import argparse
import json
import os

import numpy as np

from vt import pipeline
from vt.metrics import evaluate
from vt.camera import PRESETS
from vt.smoothing import METHODS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", help="output dir (default out/<video name>)")
    ap.add_argument("--targets", default="auto", help="'auto' or comma separated identity ids (see ids.jpg)")
    ap.add_argument("--reassign", nargs="*", default=[], metavar="T=IDS",
                    help="manual fix: from time T (s) follow these ids, e.g. 31.5=3 or 40=1,2")
    ap.add_argument("--aspect", nargs="+", default=["9:16", "4:3"])
    ap.add_argument("--preset", nargs="+", default=["low", "mid", "high"], choices=list(PRESETS),
                    help="auto drafts: low / mid / high camera movement (no beat effects - add them with "
                         "effects.py). Older presets with automatic beat effects: calm normal dynamic")
    ap.add_argument("--zoom", nargs="*", default=[], metavar="[ASPECT=]Z",
                    help="zoom for the drafts, e.g. 1.8 or 9:16=1.8 4:3=1.2 (1.0 = widest crop of that "
                         "aspect, 2.0 = 2x in). Default: auto. See zoom_preview_<aspect>.jpg to pick one. "
                         "Drafts stay within low +-0%% / mid +-5%% / high +-10%% of it, people may be cut.")
    ap.add_argument("--smooth", default="l1", choices=METHODS)
    ap.add_argument("--max-upscale", type=float, default=None,
                    help="crop may be at most this much smaller than the output (default: no limit, "
                         "1.0 = never upscale - the 4K policy)")
    ap.add_argument("--overflow", default="pad", choices=["pad", "cut"],
                    help="targets don't fit the frame: pad = widen past the frame edge (blurred fill), "
                         "cut = stay inside the frame and cut people")
    ap.add_argument("--analysis-fps", type=float, default=10.0)
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--list-ids", action="store_true", help="only run detection + write ids.jpg")
    a = ap.parse_args()

    ctx = pipeline.prepare(a.video, a.out, model=a.model, analysis_fps=a.analysis_fps)
    gal = pipeline.id_gallery(ctx, os.path.join(ctx.out_dir, "ids.jpg"))
    pipeline.id_timeline(ctx, os.path.join(ctx.out_dir, "ids_timeline.jpg"))
    print(f"identities ({gal}):")
    for i in ctx.identities:
        if i.presence >= 0.03:
            print("  ", i.summary())
    rep = ctx.id_report
    print(f"tracker ids={rep['n_tracker_ids']}  swap-splits={len(rep['splits'])}  stitches={rep['stitches']}  "
          f"calib={rep['calibration']}")
    if a.list_ids:
        return

    sig = pipeline.compute_signals(ctx, a.targets, a.reassign)
    print(f"targets: {sig['targets']}  reassign: {a.reassign}  tempo={ctx.beats['tempo']:.1f}bpm")
    summary = dict(video=a.video, info=ctx.info.to_dict(), identities=[i.summary() for i in ctx.identities],
                   identity_report=rep, targets=sig["targets"], reassign=a.reassign, outputs={})
    zoom_of = {}
    for z in a.zoom:
        asp_, _, val = z.rpartition("=")
        for x in ([asp_] if asp_ else a.aspect):
            zoom_of[x] = float(val)
    for asp in a.aspect:
        prev, auto = pipeline.zoom_preview(ctx, sig, asp, os.path.join(
            ctx.out_dir, f"zoom_preview_{asp.replace(':', 'x')}.jpg"))
        print(f"[{asp}] zoom {zoom_of.get(asp, auto)}{'' if asp in zoom_of else ' (auto)'}  preview: {prev}")
        for preset in a.preset:
            plan = pipeline.make_plan(ctx, sig, asp, preset, a.smooth, a.max_upscale, overflow=a.overflow,
                                      zoom=zoom_of.get(asp))
            cj = pipeline.crop_json(ctx, sig, plan)
            path = os.path.join(ctx.out_dir, f"crop_{asp.replace(':', 'x')}_{preset}_{a.smooth}.json")
            pipeline.save_json(cj, path)
            m = evaluate(plan, ctx.info.fps)
            summary["outputs"][f"{asp} {preset}"] = dict(json=path, output=cj["output"], metrics=m)
            print(f"[{asp} {preset}] -> {path}  out={plan['out_w']}x{plan['out_h']}  {m}")
            if m["padded_pct"] > 0:
                print(f"   note: crop extends past the frame (blurred fill) {m['padded_pct']}% of the time "
                      f"to keep every target in shot")
            if m["infeasible_pct"] > 5:
                print(f"   WARNING: targets don't fit a {asp} crop {m['infeasible_pct']}% of the time -> "
                      f"parts will be cut. Follow fewer people (--targets) or use another aspect.")
            if m["res_limited_pct"] > 50:
                print(f"   note: resolution floor active {m['res_limited_pct']}% of the time "
                      f"(source too small for tighter framing at max_upscale={a.max_upscale})")
    with open(os.path.join(ctx.out_dir, "analysis.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))


if __name__ == "__main__":
    main()
