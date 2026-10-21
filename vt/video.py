"""Video probing and frame IO.

All coordinates in this project are in *display* space, i.e. after applying the
rotation metadata phones write (most samples are stored landscape + rotate=90).
OpenCV (>=4.5, FFmpeg backend) and the ffmpeg CLI both auto-rotate by default,
so analysis and rendering agree as long as nobody disables that.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int          # display width (after rotation)
    height: int         # display height
    fps: float
    fps_str: str        # exact rate for ffmpeg, e.g. "30000/1001"
    n_frames: int
    duration: float
    has_audio: bool

    def to_dict(self):
        return dict(width=self.width, height=self.height, fps=self.fps, fps_str=self.fps_str,
                    n_frames=self.n_frames, duration=self.duration, has_audio=self.has_audio)


def probe(path: str) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        check=True, capture_output=True, text=True).stdout
    meta = json.loads(out)
    v = next(s for s in meta["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in meta["streams"])
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    w, h = int(v["width"]), int(v["height"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    fps_str = v.get("avg_frame_rate") or v["r_frame_rate"]
    if fps_str in ("0/0", "0"):
        fps_str = v["r_frame_rate"]
    fps = float(Fraction(fps_str))
    duration = float(meta["format"]["duration"])
    n = int(v.get("nb_frames") or round(duration * fps))
    return VideoInfo(path, w, h, fps, fps_str, n, duration, has_audio)


def iter_frames(path: str, step: int = 1):
    """Yield (frame_idx, bgr_frame) for every `step`-th frame (display orientation)."""
    cap = cv2.VideoCapture(path)
    idx = 0
    try:
        while True:
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, frame
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()


def read_frame(path: str, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {idx} of {path}")
    return frame


def load_audio(path: str, sr: int = 22050) -> np.ndarray:
    """Decode the audio track to mono float32 via ffmpeg (librosa can't read AAC/mp4 reliably)."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()
