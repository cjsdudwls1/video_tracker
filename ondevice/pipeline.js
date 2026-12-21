// On-device pipeline: decode -> pose (ONNX Runtime Web) -> track -> identities -> camera drafts
// -> export. Everything runs in this browser tab; nothing is uploaded.

import { letterbox, toTensorData, decode as decodeYolo, INPUT } from "./core/yolo.js";
import { ByteTracker } from "./core/tracker.js";
import { describe, overlapRatio } from "./core/appearance.js";
import { resolve, autoTargets } from "./core/identity.js";
import { targetBoxes, travelSpeed, planDraft, autoZoom, outputSize, aspectNum, FRAMING } from "./core/camera.js";
import { stillCrop } from "./layout.js";
import { setMp4box, openMp4, decodeAll, displayTransform, pickEncoder, copyAudio, sampleRange } from "./media.js";

const ANALYSIS_FPS = 10;
const Q = new URLSearchParams(location.search);
// ?size=480 uses the smaller model; ?threads=N overrides the WASM thread count (comparison runs)
const SIZE = Q.get("size") === "480" ? 480 : INPUT;
const MODEL = SIZE === 480 ? "./vendor/pose480.onnx" : "./vendor/pose.onnx";
// WASM threads need cross-origin isolation (COOP/COEP headers). 4 = the big cores of a typical phone.
const THREADS = crossOriginIsolated ? Math.max(1, +Q.get("threads") || Math.min(4, navigator.hardwareConcurrency || 1)) : 1;
let RT = null;          // loaded runtime

async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

/** Load libraries, the pose model and the LP solver. Tries WebGPU first, then WASM. */
export async function loadRuntime(onStatus = () => {}) {
  if (RT) return RT;
  const t0 = performance.now();
  onStatus("라이브러리 불러오는 중");
  const [ort, mp4box, muxer, highsMod] = await Promise.all([
    import("./vendor/ort.mjs"), import("./vendor/mp4box/mp4box.all.mjs"), import("./vendor/mp4-muxer.mjs"), import("./vendor/highs.mjs"),
  ]);
  setMp4box(mp4box);
  onStatus("AI 모델 받는 중 (약 40MB, 처음 한 번)");
  const [p0, p1, model, highsWasm] = await Promise.all([
    fetchBytes("./vendor/ort-wasm.part0"), fetchBytes("./vendor/ort-wasm.part1"), fetchBytes(MODEL), fetchBytes("./vendor/highs.wasm"),
  ]);
  const wasm = new Uint8Array(p0.length + p1.length); wasm.set(p0); wasm.set(p1, p0.length);
  ort.env.wasm.wasmBinary = wasm.buffer;
  ort.env.wasm.numThreads = THREADS;
  ort.env.wasm.proxy = false;
  const highs = await highsMod.default({ wasmBinary: highsWasm });
  onStatus("AI 모델 준비 중");
  let session = null, backend = null, gpuError = null;
  // ?backend=wasm forces the CPU path (testing; software-emulated WebGPU is slower than WASM)
  const forced = new URLSearchParams(location.search).get("backend");
  const hasGpu = forced !== "wasm" && !!(navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
  if (hasGpu) {
    try { session = await ort.InferenceSession.create(model, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" }); backend = "webgpu"; }
    catch (e) { gpuError = String(e && e.message || e).slice(0, 160); }
  }
  if (!session) { session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }); backend = "wasm"; }
  // warm-up run (shader compilation on WebGPU)
  const dummy = new ort.Tensor("float32", new Float32Array(3 * SIZE * SIZE), [1, 3, SIZE, SIZE]);
  const tw = performance.now();
  await session.run({ [session.inputNames[0]]: dummy });
  RT = { ort, muxer, highs, session, backend, gpuError, threads: backend === "wasm" ? THREADS : null, size: SIZE, isolated: crossOriginIsolated, loadMs: performance.now() - t0, warmupMs: performance.now() - tw };
  return RT;
}

/** Analyse a video File/Blob. onProgress({stage, frac, fps}) */
export async function analyze(blob, onProgress = () => {}) {
  const rt = await loadRuntime((s) => onProgress({ stage: s, frac: 0 }));
  const t0 = performance.now();
  const mp4 = await openMp4(blob);
  const step = Math.max(1, Math.round(mp4.fps / ANALYSIS_FPS));
  const lb = letterbox(mp4.W, mp4.H, SIZE);
  const cv = new OffscreenCanvas(SIZE, SIZE), cx = cv.getContext("2d", { willReadFrequently: true });
  const D = displayTransform(mp4);
  const tracker = new ByteTracker(), dets = [], sampleFrames = [], thumbs = [];
  let inferMs = 0, nInfer = 0, drawMs = 0, readMs = 0, postMs = 0;
  const tDecode = performance.now();
  const inName = rt.session.inputNames[0], outName = rt.session.outputNames[0];
  await decodeAll(mp4, async (idx, frame) => {
    if (idx % step) { frame.close(); return; }
    const t1 = performance.now();
    cx.setTransform(1, 0, 0, 1, 0, 0);
    cx.fillStyle = "rgb(114,114,114)"; cx.fillRect(0, 0, SIZE, SIZE);
    cx.setTransform(lb.r, 0, 0, lb.r, lb.left, lb.top);
    cx.transform(...D);
    cx.drawImage(frame, 0, 0);
    frame.close();
    const t2 = performance.now();
    const rgba = cx.getImageData(0, 0, SIZE, SIZE).data;
    const ti = performance.now();
    drawMs += t2 - t1; readMs += ti - t2;
    const out = await rt.session.run({ [inName]: new rt.ort.Tensor("float32", toTensorData(rgba, SIZE), [1, 3, SIZE, SIZE]) });
    const o = out[outName];
    const tp = performance.now();
    inferMs += tp - ti; nInfer++;
    const raw = decodeYolo(o.data, o.dims[2], lb);
    o.dispose?.();
    const tracked = tracker.update(raw);
    const occ = overlapRatio(tracked.map((x) => x.det.box));
    tracked.forEach(({ tid, det }, k) => dets.push({
      frame: idx, t: idx / mp4.fps, tid, box: det.box, conf: det.conf, kpts: det.kpts,
      feat: describe(rgba, lb, det.box, det.kpts), occ: occ[k],
    }));
    sampleFrames.push(idx);
    if (sampleFrames.length % Math.round(ANALYSIS_FPS * 2) === 1) thumbs.push({ frame: idx, bitmap: await createImageBitmap(cv, { resizeWidth: 320, resizeHeight: 320 }) });
    postMs += performance.now() - tp;
    onProgress({ stage: "분석 중", frac: idx / mp4.nFrames, fps: nInfer / ((performance.now() - tDecode) / 1000) });
  });
  const analyzeMs = performance.now() - tDecode;
  const tr0 = performance.now();
  const res = resolve(dets, sampleFrames.length, step);
  const resolveMs = performance.now() - tr0;
  return {
    mp4, step, lb, dets, sampleFrames, thumbs, ...res, autoTargets: autoTargets(res.identities),
    timing: { analyzeMs, inferMsPerFrame: inferMs / Math.max(nInfer, 1), nInfer, resolveMs, openMs: tDecode - t0,
      breakdownMs: { infer: inferMs, draw: drawMs, readPixels: readMs, post: postMs, decodeAndWait: analyzeMs - inferMs - drawMs - readMs - postMs } },
    backend: rt.backend, gpuError: rt.gpuError, loadMs: rt.loadMs, warmupMs: rt.warmupMs,
  };
}

// On-device only (server parity tests use DRAFTS as is): "high" also breathes in and out more.
const TUNE = { high: { travel: 0.8, band: 0.25 } };

/**
 * Cheap part of the drafts for one (targets, aspect, framing): the targets' union box per analysed frame,
 * travel speed and zoom. The drafts themselves (LP solves) are filled in on demand by planOne.
 * zoom: null = automatic from `framing` (close/normal/wide).
 */
export function prepareDrafts(A, targets, aspect, zoom = null, framing = "normal", range = null) {
  const { mp4, dets, ident, sampleFrames } = A;
  const union = targetBoxes(dets, ident, targets, sampleFrames, mp4.fps);
  const travel = travelSpeed(union, sampleFrames.map((f) => f / mp4.fps));
  // auto zoom measured inside the trim (A.range): a trimmed walk-in should not widen it
  range = range || A.range || null;
  // the kept part (trim) also drives "가운데 · 고정" and the cut warning: the still camera holds the range danced
  // in the exported span, not the walk-in that was cut away
  const kept = range ? keptSamples(union, sampleFrames, range) : { union, frames: sampleFrames };
  const z = zoom || autoZoom(kept.union, aspect, mp4.W, mp4.H, FRAMING[framing]);
  return { drafts: {}, union, kept, travel, zoom: z, aspect, framing, targets: targets.slice(), nFrames: mp4.nFrames, planMs: 0 };
}

// ---- planning in workers (plan_worker.js): one draft = two LP solves, 0.6-1 s each on a desktop CPU and
// more on a phone, which froze the page. Two workers: "fg" plans what the user is waiting for, "bg" plans
// the other movement drafts meanwhile, so a tap never waits behind background work. Each runs one job at
// a time. Without workers (or with ?planner=main) drafts the user waits for are planned on this thread.
const PW = { fg: null, bg: null };            // {w, queue, cur, n} | null = not started | false = unavailable
function planner(role) {
  if (PW[role] !== null) return PW[role];
  PW[role] = false;
  if (Q.get("planner") === "main" || typeof Worker === "undefined") return false;
  try {
    const w = new Worker(new URL("./plan_worker.js", import.meta.url), { type: "module" }), pw = { w, queue: [], cur: null, n: 0 };
    // the worker or its solver failed to load: no more workers; what somebody waits for is planned here
    const giveUp = () => {
      const jobs = [pw.cur, ...pw.queue];
      w.terminate();
      for (const r of ["fg", "bg"]) if (PW[r]) { jobs.push(PW[r].cur, ...PW[r].queue); PW[r].w.terminate(); }
      PW.fg = PW.bg = false;
      for (const job of new Set(jobs)) if (job) { if (job.background) delete job.P.pending[job.args.draft]; else runHere(job); }
    };
    w.onmessage = ({ data }) => {
      if (data.init) { giveUp(); return; }
      const job = pw.cur; pw.cur = null;
      if (data.error) job.reject(new Error(data.error)); else job.resolve(data);
      pump(pw);
    };
    w.onerror = (e) => { e.preventDefault?.(); giveUp(); };
    PW[role] = pw;
  } catch { PW[role] = false; }
  return PW[role];
}
function pump(pw) {
  if (!pw || pw.cur || !pw.queue.length) return;
  pw.cur = pw.queue.shift();
  pw.w.postMessage({ id: ++pw.n, args: pw.cur.args });
}
function runHere(job) {
  try { const t0 = performance.now(), plan = planDraft({ ...job.args, highs: RT.highs }); job.resolve({ plan, ms: performance.now() - t0 }); }
  catch (e) { job.reject(e); }
}
/** Start the planning worker early so its solver is compiled before the first draft is needed. */
export function warmPlanner() { planner("fg"); }

/**
 * One draft, cached in P.drafts. -> Promise of the plan. background: plan it only if a worker can do it
 * without freezing the page (resolves null otherwise).
 */
export function planOne(A, P, draft, { background = false } = {}) {
  if (P.drafts[draft]) return Promise.resolve(P.drafts[draft]);
  P.pending ??= {};
  let job = P.pending[draft];
  if (job) {
    if (!background && job.background) {          // now somebody waits for it: if it has not started, plan it in front
      job.background = false;
      const bq = PW.bg ? PW.bg.queue : [], i = bq.indexOf(job);
      if (i >= 0) { bq.splice(i, 1); enqueue(job); }
    }
    return job.promise;
  }
  if (background && !planner("fg")) return Promise.resolve(null);
  const { mp4, sampleFrames } = A;
  job = { P, background, args: { union: P.union, travel: P.travel, sampleFrames, fps: mp4.fps, nFrames: mp4.nFrames, W: mp4.W, H: mp4.H,
    aspect: P.aspect, draft, zoom: P.zoom, tune: TUNE[draft] || null } };
  job.promise = new Promise((res, rej) => { job.resolve = res; job.reject = rej; }).then(
    ({ plan, ms }) => { P.drafts[draft] = plan; P.planMs += ms; delete P.pending[draft]; return plan; },
    (e) => { delete P.pending[draft]; throw e; });
  P.pending[draft] = job;
  enqueue(job);
  return job.promise;
}
function enqueue(job) {
  const pw = planner(job.background ? "bg" : "fg");
  if (pw) { pw.queue.push(job); pump(pw); }
  else if (job.background) delete job.P.pending[job.args.draft];
  else runHere(job);
}

/** Drop queued background drafts (the user moved on); they are planned again when asked for. */
export function dropBackground() {
  if (!PW.bg) return;
  for (const job of PW.bg.queue) delete job.P.pending[job.args.draft];
  PW.bg.queue = [];
}

/** All three camera drafts at once (low / mid / high), on this thread. */
export function makeDrafts(A, targets, aspect, zoom = null, framing = "normal") {
  const P = prepareDrafts(A, targets, aspect, zoom, framing), { mp4, sampleFrames } = A, t0 = performance.now();
  for (const draft of ["low", "mid", "high"]) {
    P.drafts[draft] = planDraft({ union: P.union, travel: P.travel, sampleFrames, fps: mp4.fps, nFrames: mp4.nFrames, W: mp4.W, H: mp4.H,
      aspect: P.aspect, draft, zoom: P.zoom, highs: RT.highs, tune: TUNE[draft] });
  }
  P.planMs = performance.now() - t0;
  return P;
}

/** union boxes and their sample frames restricted to frames [i0, i1) (all of them when none falls inside) */
function keptSamples(union, sampleFrames, [i0, i1]) {
  const keep = sampleFrames.map((f) => f >= i0 && f < i1);
  if (!keep.some(Boolean)) return { union, frames: sampleFrames };
  return { union: union.map((col) => col.filter((_, s) => keep[s])), frames: sampleFrames.filter((_, s) => keep[s]) };
}

/**
 * Placement of the video in the output frame (like phone editors):
 *  fill   = the tracked crop as planned (default)
 *  fit    = the whole source inside the frame, blurred copy behind it (drawCrop pads anything outside)
 *  center = a still camera holding the targets' whole movement range (layout.js stillCrop; needs P)
 * plan may be null for fit / center (they do not use the drafts); P = prepareDrafts() output.
 */
export function layoutPlan(plan, layout, aspect, W, H, P = null) {
  if (!layout || layout === "fill") return plan;
  const n = plan ? plan.cx.length : P.nFrames, a = aspectNum(aspect), f = (v) => new Float64Array(n).fill(v);
  if (layout === "fit") { const h = Math.max(H, W / a); return { ...plan, cx: f(W / 2), cy: f(H / 2), w: f(h * a), h: f(h) }; }
  const c = (P.still ??= stillCrop((P.kept || P).union, aspect, W, H, P.zoom, FRAMING[P.framing]));
  return { ...plan, cx: f(c.cx), cy: f(c.cy), w: f(c.w), h: f(c.h) };
}

/** Draw one output frame: crop (display px) of `src` (VideoFrame in coded orientation, or a
 * display-oriented image when D is identity) onto ctx of size ow x oh. c.angle (deg, optional)
 * rotates the crop about its centre (vt/render.affine convention). */
export function drawCrop(ctx, src, D, W, H, c, ow, oh) {
  const s = c.h / oh, th = ((c.angle || 0) * Math.PI) / 180;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const ex = (c.w / 2) * Math.cos(Math.abs(th)) + (c.h / 2) * Math.sin(Math.abs(th)), ey = (c.w / 2) * Math.sin(Math.abs(th)) + (c.h / 2) * Math.cos(Math.abs(th));
  const inside = c.cx - ex >= -0.5 && c.cx + ex <= W + 0.5 && c.cy - ey >= -0.5 && c.cy + ey <= H + 0.5;
  if (!inside) {                                  // padded wide shot: blurred cover fill
    const k = Math.max(ow / W, oh / H) * 1.1;
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, ow, oh);
    if ("filter" in ctx) ctx.filter = "blur(16px) brightness(0.55)";
    ctx.setTransform(k, 0, 0, k, (ow - W * k) / 2, (oh - H * k) / 2);
    ctx.transform(...D);
    ctx.drawImage(src, 0, 0);
    if ("filter" in ctx) ctx.filter = "none";
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }
  // output = R(-angle) (display - C) / s + o/2 ; display = D * coded
  if (th) {
    const co = Math.cos(th) / s, si = Math.sin(th) / s;
    ctx.setTransform(co, -si, si, co, ow / 2 - co * c.cx - si * c.cy, oh / 2 + si * c.cx - co * c.cy);
  } else ctx.setTransform(1 / s, 0, 0, 1 / s, ow / 2 - c.cx / s, oh / 2 - c.cy / s);
  ctx.transform(...D);
  ctx.drawImage(src, 0, 0);
}

/** Render the chosen draft to an MP4 Blob (H.264 when the device can, audio copied).
 * range = [i0, i1) frames: trimmed output starting at 0 (audio cut to the same span). */
export async function exportVideo(A, plan, aspect, onProgress = () => {}, { range = null } = {}) {
  const { mp4 } = A;
  if (range && range[0] <= 0 && range[1] >= mp4.nFrames) range = null;
  const span = range ? sampleRange(mp4, range) : null, base = span ? Math.round(span.t0 * 1e6) : 0;
  const nOut = range ? range[1] - range[0] : mp4.nFrames;
  const [ow, oh] = outputSize(aspect, mp4.W, mp4.H);
  const { mux, cfg } = await pickEncoder(ow, oh, mp4.fps);
  if (Q.get("latency") === "realtime") cfg.latencyMode = "realtime";
  const target = new RT.muxer.ArrayBufferTarget();
  const muxer = new RT.muxer.Muxer({
    target, fastStart: "in-memory", firstTimestampBehavior: "offset",
    video: { codec: mux, width: ow, height: oh, frameRate: Math.round(mp4.fps) },
    audio: mp4.audio ? { codec: "aac", sampleRate: mp4.audio.sampleRate, numberOfChannels: mp4.audio.channels } : undefined,
  });
  let encErr = null;
  const enc = new VideoEncoder({ output: (chunk, meta) => muxer.addVideoChunk(chunk, meta), error: (e) => { encErr = e; } });
  enc.configure(cfg);
  const cv = new OffscreenCanvas(ow, oh), ctx = cv.getContext("2d");
  const D = displayTransform(mp4), gop = Math.max(1, Math.round(mp4.fps * 2));
  const t0 = performance.now();
  let drawMs = 0, frameMs = 0, encodeCallMs = 0, encodeWaitMs = 0;
  await decodeAll(mp4, async (i, frame) => {
    const k = Math.min(i, plan.cx.length - 1), j = range ? i - range[0] : i;
    const t1 = performance.now();
    drawCrop(ctx, frame, D, mp4.W, mp4.H, { cx: plan.cx[k], cy: plan.cy[k], w: plan.w[k], h: plan.h[k], angle: plan.angle ? plan.angle[k] : 0 }, ow, oh);
    const t2 = performance.now();
    const vf = new VideoFrame(cv, { timestamp: frame.timestamp - base, duration: frame.duration ?? Math.round(1e6 / mp4.fps) });
    frame.close();
    const t3 = performance.now();
    enc.encode(vf, { keyFrame: j % gop === 0 });
    vf.close();
    const t4 = performance.now();
    while (enc.encodeQueueSize > 4) { if (encErr) throw encErr; await new Promise((r) => setTimeout(r, 5)); }
    drawMs += t2 - t1; frameMs += t3 - t2; encodeCallMs += t4 - t3; encodeWaitMs += performance.now() - t4;
    onProgress({ frac: (j + 1) / nOut, fps: (j + 1) / ((performance.now() - t0) / 1000) });
  }, { range });
  const tFlush = performance.now();
  await enc.flush();
  if (encErr) throw encErr;
  enc.close();
  const tAudio = performance.now();
  await copyAudio(mp4, muxer, span ? [span.t0, span.t1] : null);
  muxer.finalize();
  const end = performance.now();
  const breakdownMs = { draw: drawMs, videoFrame: frameMs, encodeCall: encodeCallMs, encodeWait: encodeWaitMs, flush: tAudio - tFlush, audioAndMux: end - tAudio,
    decodeAndWait: tFlush - t0 - drawMs - frameMs - encodeCallMs - encodeWaitMs };
  return { blob: new Blob([target.buffer], { type: "video/mp4" }), ms: end - t0, codec: cfg.codec, hw: cfg.hardwareAcceleration, latency: cfg.latencyMode, width: ow, height: oh, breakdownMs,
    frames: nOut, seconds: span ? span.t1 - span.t0 : mp4.duration };
}

export { aspectNum, outputSize };
export { coverage } from "./layout.js";
