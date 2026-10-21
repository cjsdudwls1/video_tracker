"""Pose detection + tracking pass (the only expensive step). Result is cached as dets.npz.

Each row = one person detection on one sampled frame:
  frame (int), t (s), tid (tracker id, -1 = untracked), box (x1,y1,x2,y2 px),
  conf, kpts (17x3: x, y, conf), feat (appearance descriptor), occ (overlap ratio with others)
"""
from __future__ import annotations

import os
import time

import numpy as np

from .appearance import describe, overlap_ratio
from .video import VideoInfo, iter_frames

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def analysis_step(fps: float, target_fps: float) -> int:
    return max(1, int(round(fps / target_fps)))


def run_detection(info: VideoInfo, model_name: str = "yolo11s-pose.pt", target_fps: float = 10.0,
                  imgsz: int = 640, tracker: str | None = None, log=print) -> dict:
    from ultralytics import YOLO

    model_path = model_name if os.path.exists(model_name) else os.path.join(ROOT, "models", model_name)
    model = YOLO(model_path)
    tracker = tracker or os.path.join(ROOT, "configs", "botsort_static.yaml")
    step = analysis_step(info.fps, target_fps)

    rows = {k: [] for k in ("frame", "t", "tid", "box", "conf", "kpts", "feat", "occ")}
    t0 = time.time()
    n_done = 0
    for idx, frame in iter_frames(info.path, step):
        res = model.track(frame, persist=True, tracker=tracker, imgsz=imgsz, classes=[0],
                          conf=0.25, verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else -np.ones(len(boxes), int)
            kpts = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((len(boxes), 17, 3))
            occ = overlap_ratio(boxes)
            for i in range(len(boxes)):
                rows["frame"].append(idx)
                rows["t"].append(idx / info.fps)
                rows["tid"].append(ids[i])
                rows["box"].append(boxes[i])
                rows["conf"].append(confs[i])
                rows["kpts"].append(kpts[i])
                rows["feat"].append(describe(frame, boxes[i], kpts[i]))
                rows["occ"].append(occ[i])
        n_done += 1
        if n_done % 100 == 0:
            el = time.time() - t0
            log(f"  det {idx}/{info.n_frames} frames  ({n_done / el:.1f} it/s)")
    dets = {
        "frame": np.array(rows["frame"], np.int32),
        "t": np.array(rows["t"], np.float32),
        "tid": np.array(rows["tid"], np.int32),
        "box": np.array(rows["box"], np.float32).reshape(-1, 4),
        "conf": np.array(rows["conf"], np.float32),
        "kpts": np.array(rows["kpts"], np.float32).reshape(-1, 17, 3),
        "feat": np.array(rows["feat"], np.float32),
        "occ": np.array(rows["occ"], np.float32),
        "step": np.int32(step),
        "sample_frames": np.arange(0, info.n_frames, step, dtype=np.int32),
    }
    log(f"  detection done: {n_done} sampled frames, {len(dets['frame'])} dets, {time.time() - t0:.0f}s")
    return dets


def load_or_run(info: VideoInfo, cache_path: str, **kw) -> dict:
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}
    dets = run_detection(info, **kw)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **dets)
    return dets
