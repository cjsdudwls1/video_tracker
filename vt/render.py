"""JSON -> video. Decoding with OpenCV, one sub-pixel affine resample per frame (crop + scale + tilt),
encoding + original audio with ffmpeg.

Why not ffmpeg's crop filter: its crop position is integer pixels and its size is fixed at init,
so a smooth virtual camera turns into 1px stair-steps (visible jitter) and per-frame zoom/tilt
needs a filter chain per segment. warpAffine does crop+scale+rotate in a single interpolation.
"""
from __future__ import annotations

import json
import subprocess

import cv2
import numpy as np

from .video import probe


def load_crop(path):
    with open(path) as f:
        return json.load(f)


def crop_arrays(cj, W, H):
    fr = cj["frames"]
    cx = np.array([f["cx"] for f in fr]) * W
    cy = np.array([f["cy"] for f in fr]) * H
    w = np.array([f["w"] for f in fr]) * W
    h = np.array([f["h"] for f in fr]) * H
    ang = np.array([f["angle"] for f in fr])
    return cx, cy, w, h, ang


def affine(cx, cy, h, angle, ow, oh):
    """2x3 matrix mapping output pixel (u,v) -> source pixel (inverse map for warpAffine)."""
    s = h / oh
    th = np.radians(angle)
    c, sn = np.cos(th) * s, np.sin(th) * s
    # src = C + R*s*(p + 0.5 - o/2) - 0.5   (pixel-centre convention)
    du, dv = 0.5 - ow / 2, 0.5 - oh / 2
    tx = cx + c * du - sn * dv - 0.5
    ty = cy + sn * du + c * dv - 0.5
    return np.array([[c, -sn, tx], [sn, c, ty]], np.float64)


def warp(frame, cx, cy, h, angle, ow, oh):
    s = h / oh
    if s > 1.25:   # big downscale (4K source): area-filter first to avoid aliasing
        k = s
        frame = cv2.resize(frame, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        cx, cy, h = cx / k, cy / k, h / k
    M = affine(cx, cy, h, angle, ow, oh)
    return cv2.warpAffine(frame, M, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def ffmpeg_writer(out_path, ow, oh, fps_str, audio_src=None, crf=18, preset="fast"):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
           "-r", fps_str, "-i", "-"]
    if audio_src:
        cmd += ["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-shortest", out_path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render(video, crop_path, out_path, out_size=None, overlay=None, crf=18, preset="fast", log=print):
    """overlay(idx, frame, out_frame) -> frame to write (used by the debug renderer)."""
    info = probe(video)
    cj = load_crop(crop_path)
    ow, oh = out_size or (cj["output"]["width"], cj["output"]["height"])
    cx, cy, w, h, ang = crop_arrays(cj, info.width, info.height)
    n = len(cx)
    cap = cv2.VideoCapture(video)
    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != info.width or frame.shape[0] != info.height:
            raise RuntimeError("decoded frame size != display size (rotation metadata not applied?)")
        i = min(idx, n - 1)
        out = warp(frame, cx[i], cy[i], h[i], ang[i], ow, oh)
        if overlay is not None:
            out = overlay(idx, frame, out)
        if writer is None:
            writer = ffmpeg_writer(out_path, out.shape[1], out.shape[0], info.fps_str,
                                   video if info.has_audio else None, crf, preset)
        writer.stdin.write(np.ascontiguousarray(out).tobytes())
        idx += 1
    cap.release()
    writer.stdin.close()
    writer.wait()
    if writer.returncode:
        raise RuntimeError("ffmpeg failed")
    log(f"  wrote {out_path} ({idx} frames)")
    return out_path
