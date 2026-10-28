#!/usr/bin/env python
"""Add zoom-punch / tilt effects to an auto draft at positions you pick (VLLO-style last step).

  # 1) see the beat markers (candidate positions; *** = strongest 10%, ** = top 25%, * = top 55%)
  python effects.py out/duo/crop_9x16_mid_l1.json --list
  # 2) add effects: single points (snap to the nearest beat within 0.15 s) ...
  python effects.py out/duo/crop_9x16_mid_l1.json --add 12.4 15.2:tilt 20.1:punch:strong
  #    ... and/or every strong beat in a section:  START-END[:min_tier[:type]]
  python effects.py out/duo/crop_9x16_mid_l1.json --beats 8-16:2 22-28:3:tilt
  # 3) render
  python render.py samples/duo.mp4 out/duo/crop_9x16_mid_l1_fx.json

type: punch | tilt | both (default)   strength: light | mid | strong (default: from the beat's tier)
"""
import argparse
import json
import os

from vt import effects as fx
from vt.pipeline import save_json

STARS = {3: "***", 2: "** ", 1: "*  ", 0: "   "}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop_json", help="auto draft from analyze.py")
    ap.add_argument("--list", action="store_true", help="print beat markers and exit")
    ap.add_argument("--min-tier", type=int, default=1, help="for --list: hide weaker beats")
    ap.add_argument("--add", nargs="*", default=[], metavar="T[:TYPE[:STRENGTH]]")
    ap.add_argument("--beats", nargs="*", default=[], metavar="START-END[:MIN_TIER[:TYPE]]")
    ap.add_argument("--no-snap", action="store_true", help="use the given times exactly")
    ap.add_argument("--allow-cut", action="store_true", help="let punches cut into the dancers")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()

    cj = json.load(open(a.crop_json))
    markers = cj.get("beats", {}).get("markers", [])
    if a.list:
        print(f"tempo {cj['beats'].get('tempo')} bpm, {len(markers)} beats")
        for m in markers:
            if m["tier"] >= a.min_tier:
                print(f"  {m['t']:7.2f}s  {STARS[m['tier']]}  (rank {m['rank']:.2f})")
        return

    events = []
    for s in a.add:
        parts = s.split(":")
        events.append(dict(t=float(parts[0]), type=parts[1] if len(parts) > 1 else "both",
                           strength=parts[2] if len(parts) > 2 else None, snap=not a.no_snap))
    for s in a.beats:
        parts = s.split(":")
        start, end = map(float, parts[0].split("-"))
        tier = int(parts[1]) if len(parts) > 1 else 2
        kind = parts[2] if len(parts) > 2 else "both"
        events += [dict(t=m["t"], type=kind, snap=True) for m in fx.select_beats(markers, start, end, tier)]
    if not events:
        ap.error("nothing to add (use --add / --beats, or --list to see beat markers)")

    out = fx.apply(cj, events, protect_body=not a.allow_cut)
    path = a.output or os.path.splitext(a.crop_json)[0] + "_fx.json"
    save_json(out, path)
    for e in out["effects"]:
        print(f"  {e['t']:7.2f}s  {e['type']:5s} {e['strength']:6s} {'(snapped to beat)' if e['snapped'] else ''}")
    print(f"{len(out['effects'])} effects -> {path}")


if __name__ == "__main__":
    main()
