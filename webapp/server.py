"""Mobile-web editor backend (MVP).

  upload -> 720p proxy (for the browser + fast CPU analysis) -> pose/track/beats -> auto draft
  -> the browser edits keyframes/effects -> /bake turns the edit into per-frame crops for the
  preview -> /export renders the ORIGINAL video with the same crops.

Run:  .venv/bin/uvicorn webapp.server:app --host 0.0.0.0 --port 8000
Env:  VT_DATA (default ./data)   VT_PASSWORD (optional shared password)
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import traceback
import uuid

import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from vt import camera, effects, identity, keyframes, pipeline
from vt.render import render
from vt.video import probe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("VT_DATA", os.path.join(ROOT, "data")))
PASSWORD = os.environ.get("VT_PASSWORD", "")
ASPECTS = ("9:16", "4:3")
os.makedirs(DATA, exist_ok=True)

app = FastAPI(title="video_tracker editor")


# ------------------------------------------------------------------ auth (one shared password)
def _token():
    return hashlib.sha256(("vt:" + PASSWORD).encode()).hexdigest()


@app.middleware("http")
async def auth(request: Request, call_next):
    path = request.url.path
    if PASSWORD and path.startswith("/api/") and path != "/api/login":
        if request.cookies.get("vt_auth") != _token():
            return JSONResponse({"detail": "login required"}, status_code=401)
    return await call_next(request)


@app.post("/api/login")
def login(body: dict = Body(...)):
    if not PASSWORD or body.get("password") == PASSWORD:
        r = JSONResponse({"ok": True})
        r.set_cookie("vt_auth", _token(), max_age=60 * 60 * 24 * 30, httponly=True, samesite="lax")
        return r
    raise HTTPException(403, "wrong password")


# ------------------------------------------------------------------ project storage
def pdir(pid):
    d = os.path.join(DATA, os.path.basename(pid))
    if not os.path.isdir(d):
        raise HTTPException(404, "no such project")
    return d


def read_meta(pid):
    with open(os.path.join(pdir(pid), "meta.json")) as f:
        return json.load(f)


def write_meta(pid, **kw):
    path = os.path.join(DATA, pid, "meta.json")
    meta = {}
    if os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
    meta.update(kw)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, path)
    return meta


def akey(aspect):
    if aspect.replace("x", ":") not in ASPECTS:
        raise HTTPException(400, "aspect must be 9x16 or 4x3")
    return aspect.replace(":", "x")


# ------------------------------------------------------------------ analysis context cache
_ctx_cache: dict = {}
_ctx_lock = threading.Lock()


def get_ctx(pid):
    with _ctx_lock:
        if pid not in _ctx_cache:
            d = pdir(pid)
            _ctx_cache[pid] = dict(ctx=pipeline.prepare(os.path.join(d, "proxy.mp4"), d, log=lambda *_: None),
                                   sig={})
        return _ctx_cache[pid]


def get_sig(pid, targets):
    c = get_ctx(pid)
    key = ",".join(map(str, sorted(targets)))
    if key not in c["sig"]:
        c["sig"][key] = pipeline.compute_signals(c["ctx"], key)
    return c["ctx"], c["sig"][key]


def draft_doc(pid, aspect, preset="mid", zoom=None, targets=None):
    """Automatic draft -> editable document (keyframes + beat markers, no effects)."""
    ctx = get_ctx(pid)["ctx"]
    targets = targets or identity.auto_targets(ctx.identities)
    ctx, sig = get_sig(pid, targets)
    W, H = ctx.info.width, ctx.info.height
    zoom = zoom or camera.auto_zoom(sig["union"], aspect, W, H)
    plan = pipeline.make_plan(ctx, sig, aspect, preset, "l1", zoom=zoom)
    return dict(
        aspect=aspect,
        draft=dict(preset=preset, zoom=zoom, targets=list(map(int, targets))),
        keyframes=keyframes.from_plan(plan, W, H),
        effects=[],
        markers=pipeline.beat_markers(ctx, plan),
        fps=ctx.info.fps, n_frames=ctx.info.n_frames, duration=ctx.info.duration,
        updated=time.time(),
    )


def bake(pid, doc) -> dict:
    """Edit document -> crop JSON (same format analyze.py writes, with effects baked in)."""
    ctx, sig = get_sig(pid, doc["draft"]["targets"])
    info = ctx.info
    W, H = info.width, info.height
    aspect = doc["aspect"]
    kf = doc["keyframes"]
    if not kf:
        raise HTTPException(400, "no keyframes")
    t, cx, cy, w, h = keyframes.to_dense(kf, info.n_frames, info.fps, aspect, W, H)
    box = camera._interp_box(ctx.sample_frames / info.fps, sig["union"], t)
    cj = dict(
        version=pipeline.JSON_VERSION,
        source=dict(file="source", **info.to_dict()),
        aspect=aspect,
        output=dict(zip(("width", "height"), camera.output_size(aspect, W, H))),
        coords="normalized: cx,w / source.width ; cy,h / source.height ; angle in degrees (ccw)",
        params=dict(edited=True, draft=doc["draft"]),
        beats=dict(markers=doc.get("markers", [])),
        subject=[] if box is None else (box / [W, H, W, H]).round(4).tolist(),
        frames=[dict(t=round(float(a), 4), cx=round(float(b / W), 5), cy=round(float(c / H), 5),
                     w=round(float(d / W), 5), h=round(float(e / H), 5), angle=0.0)
                for a, b, c, d, e in zip(t, cx, cy, w, h)],
    )
    fx = [dict(e, snap=False) for e in doc.get("effects", [])]   # the editor already snapped
    return effects.apply(cj, fx) if fx else cj


# ------------------------------------------------------------------ background worker
jobs: "queue.Queue[tuple]" = queue.Queue()


def _proxy(src, dst):
    info = probe(src)
    # shorter side 720, frame count preserved (indices must match the original for export),
    # short GOP so scrubbing on a phone is snappy
    scale = "scale=-2:720" if info.width >= info.height else "scale=720:-2"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", scale + ",format=yuv420p",
           "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
           "-g", "15", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", dst]
    if info.width <= 720 or info.height <= 720:
        cmd[cmd.index("-vf") + 1] = "format=yuv420p"
    subprocess.run(cmd, check=True)
    if os.environ.get("VT_WEBM_PROXY"):
        # for browsers without H.264 (e.g. open-source Chromium used in automated tests)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", dst, "-c:v", "libvpx-vp9", "-deadline", "realtime",
                        "-cpu-used", "8", "-row-mt", "1", "-b:v", "1500k", "-g", "15", "-c:a", "libopus",
                        "-b:a", "96k", os.path.splitext(dst)[0] + ".webm"], check=True)


def process(pid):
    d = os.path.join(DATA, pid)
    try:
        meta = read_meta(pid)
        src = os.path.join(d, meta["source_file"])
        write_meta(pid, status="proxy", progress=0.05)
        _proxy(src, os.path.join(d, "proxy.mp4"))
        orig, prox = probe(src), probe(os.path.join(d, "proxy.mp4"))
        write_meta(pid, status="analyzing", progress=0.15, source=orig.to_dict(), proxy=prox.to_dict())
        n_samples = prox.n_frames / max(1, round(prox.fps / 10))

        def log(msg):
            if msg.strip().startswith("det "):
                done = int(msg.split()[1].split("/")[0])
                write_meta(pid, progress=round(0.15 + 0.75 * done / max(prox.n_frames, 1), 3))
        ctx = pipeline.prepare(os.path.join(d, "proxy.mp4"), d, log=log)
        pipeline.id_gallery(ctx, os.path.join(d, "ids.jpg"))
        with _ctx_lock:
            _ctx_cache.pop(pid, None)
        auto_t = identity.auto_targets(ctx.identities)
        for asp in ASPECTS:
            doc = draft_doc(pid, asp, "mid", None, auto_t)
            _, sig = get_sig(pid, auto_t)
            pipeline.zoom_preview(ctx, sig, asp, os.path.join(d, f"zoom_preview_{akey(asp)}.jpg"))
            with open(os.path.join(d, f"edit_{akey(asp)}.json"), "w") as f:
                json.dump(doc, f)
        write_meta(pid, status="ready", progress=1.0,
                   identities=[i.summary() for i in ctx.identities if i.presence >= 0.03],
                   auto_targets=auto_t, n_samples=n_samples)
    except Exception as e:
        traceback.print_exc()
        write_meta(pid, status="error", error=str(e))


def export(pid, aspect, doc):
    d = os.path.join(DATA, pid)
    k = akey(aspect)
    try:
        write_meta(pid, **{f"export_{k}": dict(status="rendering", progress=0.0)})
        cj = bake(pid, doc)
        cpath = os.path.join(d, f"export_{k}.json")
        pipeline.save_json(cj, cpath)
        meta = read_meta(pid)
        src = os.path.join(d, meta["source_file"])
        so = meta["source"]
        size = camera.output_size(aspect, so["width"], so["height"])
        out = os.path.join(d, f"export_{k}.mp4")
        n = so["n_frames"]
        last = [0.0]

        def overlay(idx, frame, outf):   # used only for progress reporting
            if time.time() - last[0] > 1.0:
                last[0] = time.time()
                write_meta(pid, **{f"export_{k}": dict(status="rendering", progress=round(idx / max(n, 1), 3))})
            return outf
        render(src, cpath, out + ".part.mp4", out_size=size, overlay=overlay, log=lambda *_: None)
        os.replace(out + ".part.mp4", out)
        write_meta(pid, **{f"export_{k}": dict(status="done", progress=1.0, finished=time.time())})
    except Exception as e:
        traceback.print_exc()
        write_meta(pid, **{f"export_{k}": dict(status="error", error=str(e))})


def worker():
    while True:
        fn, args = jobs.get()
        try:
            fn(*args)
        finally:
            jobs.task_done()


threading.Thread(target=worker, daemon=True).start()


@app.on_event("startup")
def resume():
    """Re-queue projects that were mid-analysis when the server stopped."""
    for pid in sorted(os.listdir(DATA)):
        mp = os.path.join(DATA, pid, "meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                st = json.load(f).get("status")
            if st in ("queued", "proxy", "analyzing"):
                jobs.put((process, (pid,)))


# ------------------------------------------------------------------ API
@app.post("/api/projects")
async def create_project(file: UploadFile = File(...)):
    pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = os.path.join(DATA, pid)
    os.makedirs(d)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    src = "source" + ext
    with open(os.path.join(d, src), "wb") as f:
        shutil.copyfileobj(file.file, f, length=8 << 20)
    write_meta(pid, id=pid, name=file.filename, source_file=src, status="queued", progress=0.0,
               created=time.time())
    jobs.put((process, (pid,)))
    return {"id": pid}


@app.get("/api/projects")
def list_projects():
    out = []
    for pid in sorted(os.listdir(DATA), reverse=True):
        mp = os.path.join(DATA, pid, "meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                m = json.load(f)
            out.append({k: m.get(k) for k in ("id", "name", "status", "progress", "created")})
    return out


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return read_meta(pid)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    shutil.rmtree(pdir(pid))
    with _ctx_lock:
        _ctx_cache.pop(pid, None)
    return {"ok": True}


ALLOWED_FILES = {"proxy.mp4", "proxy.webm", "ids.jpg", "zoom_preview_9x16.jpg", "zoom_preview_4x3.jpg",
                 "export_9x16.mp4", "export_4x3.mp4"}


@app.get("/api/projects/{pid}/file/{name}")
def get_file(pid: str, name: str):
    if name not in ALLOWED_FILES:
        raise HTTPException(404)
    path = os.path.join(pdir(pid), name)
    if not os.path.exists(path):
        raise HTTPException(404)
    meta = read_meta(pid)
    fname = None
    if name.startswith("export_"):
        base = os.path.splitext(meta.get("name") or "video")[0]
        fname = f"{base}_{name.split('_')[1].split('.')[0]}.mp4"
    return FileResponse(path, filename=fname)


@app.get("/api/projects/{pid}/edit/{aspect}")
def get_edit(pid: str, aspect: str):
    path = os.path.join(pdir(pid), f"edit_{akey(aspect)}.json")
    if not os.path.exists(path):
        raise HTTPException(404, "not ready")
    with open(path) as f:
        return json.load(f)


@app.put("/api/projects/{pid}/edit/{aspect}")
def put_edit(pid: str, aspect: str, doc: dict = Body(...)):
    doc["updated"] = time.time()
    path = os.path.join(pdir(pid), f"edit_{akey(aspect)}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f)
    os.replace(path + ".tmp", path)
    return {"ok": True, "updated": doc["updated"]}


@app.post("/api/projects/{pid}/draft/{aspect}")
def new_draft(pid: str, aspect: str, body: dict = Body(...)):
    """Regenerate the automatic draft (preset low/mid/high, zoom, targets). Effects are kept."""
    preset = body.get("preset", "mid")
    if preset not in camera.DRAFTS:
        raise HTTPException(400, "preset must be low/mid/high")
    doc = draft_doc(pid, aspect.replace("x", ":"), preset, body.get("zoom"), body.get("targets"))
    doc["effects"] = body.get("effects", [])
    return doc


@app.post("/api/projects/{pid}/bake/{aspect}")
def bake_api(pid: str, aspect: str, doc: dict = Body(...)):
    """Per-frame crops for the live preview (compact arrays, normalised)."""
    cj = bake(pid, doc)
    fr = cj["frames"]
    return dict(fps=cj["source"]["fps"], output=cj["output"],
                cx=[f["cx"] for f in fr], cy=[f["cy"] for f in fr],
                w=[f["w"] for f in fr], h=[f["h"] for f in fr], angle=[f["angle"] for f in fr],
                effects=cj.get("effects", []))


@app.post("/api/projects/{pid}/export/{aspect}")
def start_export(pid: str, aspect: str, doc: dict = Body(...)):
    k = akey(aspect)
    st = read_meta(pid).get(f"export_{k}", {})
    if st.get("status") in ("queued", "rendering"):
        return st
    write_meta(pid, **{f"export_{k}": dict(status="queued", progress=0.0)})
    jobs.put((export, (pid, aspect.replace("x", ":"), doc)))
    return {"status": "queued"}


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True),
          name="static")
