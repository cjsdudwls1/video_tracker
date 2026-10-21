#!/usr/bin/env python
"""Render several crop JSONs of the same video side by side (one decode pass) with labels.

  python experiments/mosaic.py samples/duo.mp4 out/duo/cmp_smoothing.mp4 \
      out/duo/a.json:raw out/duo/b.json:l1 ...
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vt.render import crop_arrays, ffmpeg_writer, load_crop, warp  # noqa: E402
from vt.video import probe  # noqa: E402


def main(video, out_path, specs, panel_h=960):
    info = probe(video)
    items = []
    for sp in specs:
        path, _, label = sp.partition(":")
        cj = load_crop(path)
        a = cj["output"]["width"] / cj["output"]["height"]
        ph = panel_h if a < 1 else int(panel_h * 0.6) // 2 * 2
        pw = int(ph * a) // 2 * 2
        items.append((label or os.path.basename(path), crop_arrays(cj, info.width, info.height), pw, ph))
    cap = cv2.VideoCapture(video)
    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        panels = []
        for label, (cx, cy, w, h, ang), pw, ph in items:
            i = min(idx, len(cx) - 1)
            p = warp(frame, cx[i], cy[i], h[i], ang[i], pw, ph)
            cv2.putText(p, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(p, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            panels.append(p)
        hmax = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, hmax - p.shape[0], 0, 4, cv2.BORDER_CONSTANT) for p in panels]
        out = np.concatenate(panels, 1)
        out = out[:, : out.shape[1] // 2 * 2]
        if writer is None:
            writer = ffmpeg_writer(out_path, out.shape[1], out.shape[0], info.fps_str,
                                   video if info.has_audio else None, crf=24, preset="veryfast")
        writer.stdin.write(np.ascontiguousarray(out).tobytes())
        idx += 1
    writer.stdin.close()
    writer.wait()
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
