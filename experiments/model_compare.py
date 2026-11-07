#!/usr/bin/env python
"""How much do we lose with a phone-sized pose model? Compare candidate detector configs against
the current one (yolo11s-pose @ 640, out/<video>/dets.npz) on every sample:

  detection   - recall of the reference *target* boxes (IoU >= 0.5), extra boxes
  identity    - per reference target: fraction of its frames that land on one candidate identity,
                number of identity changes along its timeline, total identities found
  camera      - same draft (mid, 9:16, same zoom) planned from the candidate's detections,
                judged against the reference subject box: centre offset, cut-off, jitter
  speed       - pure model inference time per frame on this CPU (ratio matters, not absolute)

  python experiments/model_compare.py            -> results/model_compare.md
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vt import detect, identity, pipeline  # noqa: E402
from vt.metrics import evaluate  # noqa: E402
from vt.video import iter_frames, probe  # noqa: E402

VIDEOS = sys.argv[1:] or ["solo", "duo", "group3_a", "group3_b", "group3_c"]
CONFIGS = {  # name -> (model, imgsz)
    "n640": ("yolo11n-pose.pt", 640),
    "n480": ("yolo11n-pose.pt", 480),
}


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(ref, cand):
    """Greedy IoU matching per sampled frame -> {ref_row: cand_row} for IoU >= 0.5."""
    out = {}
    for f in np.unique(ref["frame"]):
        ra = np.where(ref["frame"] == f)[0]
        ca = np.where(cand["frame"] == f)[0]
        m = iou_matrix(ref["box"][ra], cand["box"][ca])
        while m.size and m.max() >= 0.5:
            i, j = np.unravel_index(np.argmax(m), m.shape)
            out[int(ra[i])] = int(ca[j])
            m[i, :] = -1
            m[:, j] = -1
    return out


def bench(model_name, imgsz, video, n=40):
    from ultralytics import YOLO
    model = YOLO(os.path.join("models", model_name))
    frames = [f for _, f in iter_frames(video, 15)][:n]
    model(frames[0], imgsz=imgsz, verbose=False)
    t0 = time.time()
    for f in frames:
        model(f, imgsz=imgsz, classes=[0], verbose=False)
    return (time.time() - t0) / len(frames) * 1000


def main():
    rows = []
    speed = {"s640": bench("yolo11s-pose.pt", 640, "samples/duo.mp4")}
    for name, (m, sz) in CONFIGS.items():
        speed[name] = bench(m, sz, "samples/duo.mp4")
    print("speed ms/frame:", {k: round(v, 1) for k, v in speed.items()}, flush=True)

    for v in VIDEOS:
        ref = pipeline.prepare(f"samples/{v}.mp4", log=lambda *_: None)
        rsig = pipeline.compute_signals(ref)
        ref_targets = rsig["targets"]
        W, H = ref.info.width, ref.info.height
        from vt.camera import auto_zoom
        zoom = auto_zoom(rsig["union"], "9:16", W, H)
        rplan = pipeline.make_plan(ref, rsig, "9:16", "mid", "l1", zoom=zoom)
        for cname, (m, sz) in CONFIGS.items():
            od = f"out/{v}_{cname}"
            os.makedirs(od, exist_ok=True)
            if not os.path.exists(f"{od}/beats.npz"):
                os.link(f"out/{v}/beats.npz", f"{od}/beats.npz")
            info = probe(f"samples/{v}.mp4")
            detect.load_or_run(info, f"{od}/dets.npz", model_name=m, imgsz=sz, log=lambda *_: None)
            cand = pipeline.prepare(f"samples/{v}.mp4", od, log=lambda *_: None)
            mt = match(ref.dets, cand.dets)
            # detection recall on the reference targets
            tgt_rows = np.where(np.isin(ref.ident, ref_targets))[0]
            recall = np.mean([r in mt for r in tgt_rows]) if len(tgt_rows) else np.nan
            extra = 1 - len(set(mt.values())) / max(len(cand.dets["frame"]), 1)
            ious = [iou_matrix(ref.dets["box"][[r]], cand.dets["box"][[c]])[0, 0] for r, c in mt.items()]
            # identity consistency per reference target
            cons, switches = [], 0
            for R in ref_targets:
                rr = [r for r in np.where(ref.ident == R)[0] if r in mt]
                rr.sort(key=lambda r: ref.dets["frame"][r])
                cid = [int(cand.ident[mt[r]]) for r in rr]
                cid = [c for c in cid if c >= 0]
                if not cid:
                    cons.append(0.0)
                    continue
                maj = np.bincount(cid).argmax()
                cons.append(np.mean(np.array(cid) == maj))
                switches += int(np.sum(np.diff(cid) != 0))
            n_ids = sum(1 for i in cand.identities if i.presence >= 0.03)
            n_ids_ref = sum(1 for i in ref.identities if i.presence >= 0.03)
            # camera: candidate's own auto targets, same draft + zoom, judged on the reference subject
            csig = pipeline.compute_signals(cand)
            cplan = pipeline.make_plan(cand, csig, "9:16", "mid", "l1", zoom=zoom)
            judged = dict(cplan, subject=rplan["subject"])
            me, mr = evaluate(judged, ref.info.fps), evaluate(rplan, ref.info.fps)
            off = np.hypot((cplan["cx"] - rplan["cx"]) / rplan["w"], (cplan["cy"] - rplan["cy"]) / rplan["h"]) * 100
            zoff = np.abs(cplan["h"] / rplan["h"] - 1) * 100
            rows.append(dict(
                video=v, config=cname, target_recall=round(recall * 100, 1), extra_boxes=round(extra * 100, 1),
                box_iou=round(float(np.mean(ious)), 3), id_consistency=round(float(np.mean(cons)) * 100, 1),
                id_switches=switches, identities=f"{n_ids} (ref {n_ids_ref})",
                same_targets=len(csig["targets"]) == len(ref_targets),
                cam_offset_mean=round(float(off.mean()), 2), cam_offset_p95=round(float(np.percentile(off, 95)), 2),
                zoom_diff_mean=round(float(zoff.mean()), 2),
                cut_frames=f"{me['cut_frames_pct']} (ref {mr['cut_frames_pct']})",
                jitter=f"{me['jitter_pct']} (ref {mr['jitter_pct']})"))
            print(rows[-1], flush=True)

    keys = list(rows[0])
    lines = ["# 폰용 작은 모델 비교 (기준: yolo11s-pose @640)", "",
             "속도 (이 서버 CPU, 순수 추론 ms/프레임): " +
             ", ".join(f"{k} {v:.0f}ms" for k, v in speed.items()), "",
             "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    os.makedirs("results", exist_ok=True)
    with open("results/model_compare.md" if not sys.argv[1:] else f"results/model_compare_{'_'.join(sys.argv[1:])}.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote results/model_compare.md")


if __name__ == "__main__":
    main()
