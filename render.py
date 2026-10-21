#!/usr/bin/env python
"""Crop JSON + source video -> reframed video (audio kept).

  python render.py samples/duo.mp4 out/duo/crop_9x16_normal_l1.json
  python render.py samples/duo.mp4 out/duo/crop_9x16_normal_l1.json --debug   # side-by-side tuning view
"""
import argparse
import os

from vt import pipeline
from vt.render import load_crop, render


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("crop_json")
    ap.add_argument("-o", "--output")
    ap.add_argument("--size", help="override output WxH, e.g. 720x1280")
    ap.add_argument("--debug", action="store_true", help="source+overlays | crop side by side")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()

    stem = os.path.splitext(a.crop_json)[0]
    out = a.output or stem + ("_debug.mp4" if a.debug else ".mp4")
    size = tuple(map(int, a.size.split("x"))) if a.size else None
    overlay = None
    if a.debug:
        from vt.debug import make_overlay
        cj = load_crop(a.crop_json)
        ctx = pipeline.prepare(a.video, os.path.dirname(a.crop_json))
        p = cj["params"]
        targets = ",".join(map(str, p["targets"]))
        times = p.get("reassign_times", [])
        # reconstruct the reassign schedule from analysis.json if present
        reassign = []
        aj = os.path.join(os.path.dirname(a.crop_json), "analysis.json")
        if times and os.path.exists(aj):
            import json
            reassign = json.load(open(aj)).get("reassign", [])
        sig = pipeline.compute_signals(ctx, targets, reassign)
        overlay = make_overlay(ctx, sig, cj)
    render(a.video, a.crop_json, out, out_size=size, overlay=overlay, crf=a.crf if not a.debug else 26,
           preset="fast" if not a.debug else "veryfast")


if __name__ == "__main__":
    main()
