// On-device pipeline: decode -> pose (ONNX Runtime Web) -> track -> identities -> camera drafts
// -> export. Everything runs in this browser tab; nothing is uploaded.

import { letterbox, toTensorData, decode as decodeYolo, INPUT } from "./core/yolo.js";
import { ByteTracker } from "./core/tracker.js";
import { describe, overlapRatio } from "./core/appearance.js";
import { resolve, autoTargets } from "./core/identity.js";
import { targetBoxes, travelSpeed, planDraft, autoZoom, outputSize, aspectNum } from "./core/camera.js";
import { setMp4box, openMp4, decodeAll, displayTransform, pickEncoder, copyAudio } from "./media.js";

const ANALYSIS_FPS = 10;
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
    fetchBytes("./vendor/ort-wasm.part0"), fetchBytes("./vendor/ort-wasm.part1"), fetchBytes("./vendor/pose.onnx"), fetchBytes("./vendor/highs.wasm"),
  ]);
  const wasm = new Uint8Array(p0.length + p1.length); wasm.set(p0); wasm.set(p1, p0.length);
  ort.env.wasm.wasmBinary = wasm.buffer;
  ort.env.wasm.numThreads = 1;          // no cross-origin isolation in the viewer -> single thread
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
  const dummy = new ort.Tensor("float32", new Float32Array(3 * INPUT * INPUT), [1, 3, INPUT, INPUT]);
  const tw = performance.now();
  await session.run({ [session.inputNames[0]]: dummy });
  RT = { ort, muxer, highs, session, backend, gpuError, loadMs: performance.now() - t0, warmupMs: performance.now() - tw };
  return RT;
}

/** Analyse a video File/Blob. onProgress({stage, frac, fps}) */
export async function analyze(blob, onProgress = () => {}) {
  const rt = await loadRuntime((s) => onProgress({ stage: s, frac: 0 }));
  const t0 = performance.now();
  const mp4 = await openMp4(blob);
  const step = Math.max(1, Math.round(mp4.fps / ANALYSIS_FPS));
  const lb = letterbox(mp4.W, mp4.H, INPUT);
  const cv = new OffscreenCanvas(INPUT, INPUT), cx = cv.getContext("2d", { willReadFrequently: true });
  const D = displayTransform(mp4);
  const tracker = new ByteTracker(), dets = [], sampleFrames = [], thumbs = [];
  let inferMs = 0, nInfer = 0;
  const tDecode = performance.now();
  const inName = rt.session.inputNames[0], outName = rt.session.outputNames[0];
  await decodeAll(mp4, async (idx, frame) => {
    if (idx % step) { frame.close(); return; }
    cx.setTransform(1, 0, 0, 1, 0, 0);
    cx.fillStyle = "rgb(114,114,114)"; cx.fillRect(0, 0, INPUT, INPUT);
    cx.setTransform(lb.r, 0, 0, lb.r, lb.left, lb.top);
    cx.transform(...D);
    cx.drawImage(frame, 0, 0);
    frame.close();
    const rgba = cx.getImageData(0, 0, INPUT, INPUT).data;
    const ti = performance.now();
    const out = await rt.session.run({ [inName]: new rt.ort.Tensor("float32", toTensorData(rgba), [1, 3, INPUT, INPUT]) });
    const o = out[outName];
    inferMs += performance.now() - ti; nInfer++;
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
    onProgress({ stage: "분석 중", frac: idx / mp4.nFrames, fps: nInfer / ((performance.now() - tDecode) / 1000) });
  });
  const analyzeMs = performance.now() - tDecode;
  const tr0 = performance.now();
  const res = resolve(dets, sampleFrames.length, step);
  const resolveMs = performance.now() - tr0;
  return {
    mp4, step, lb, dets, sampleFrames, thumbs, ...res, autoTargets: autoTargets(res.identities),
    timing: { analyzeMs, inferMsPerFrame: inferMs / Math.max(nInfer, 1), nInfer, resolveMs, openMs: tDecode - t0 },
    backend: rt.backend, gpuError: rt.gpuError, loadMs: rt.loadMs, warmupMs: rt.warmupMs,
  };
}

/** Camera drafts for the chosen targets. zoom: null = automatic. */
export function makeDrafts(A, targets, aspect, zoom = null) {
  const { mp4, dets, ident, sampleFrames } = A;
  const union = targetBoxes(dets, ident, targets, sampleFrames, mp4.fps);
  const travel = travelSpeed(union, sampleFrames.map((f) => f / mp4.fps));
  const z = zoom || autoZoom(union, aspect, mp4.W, mp4.H);
  const t0 = performance.now(), out = {};
  for (const draft of ["low", "mid", "high"]) {
    out[draft] = planDraft({ union, travel, sampleFrames, fps: mp4.fps, nFrames: mp4.nFrames, W: mp4.W, H: mp4.H, aspect, draft, zoom: z, highs: RT.highs });
  }
  return { drafts: out, zoom: z, aspect, planMs: performance.now() - t0 };
}

/** Draw one output frame: crop (display px) of `src` (VideoFrame in coded orientation, or a
 * display-oriented image when D is identity) onto ctx of size ow x oh. */
export function drawCrop(ctx, src, D, W, H, c, ow, oh) {
  const s = c.h / oh;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const inside = c.cx - c.w / 2 >= -0.5 && c.cx + c.w / 2 <= W + 0.5 && c.cy - c.h / 2 >= -0.5 && c.cy + c.h / 2 <= H + 0.5;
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
  // output = (display - C) / s + o/2 ; display = D * coded
  ctx.setTransform(1 / s, 0, 0, 1 / s, ow / 2 - c.cx / s, oh / 2 - c.cy / s);
  ctx.transform(...D);
  ctx.drawImage(src, 0, 0);
}

/** Render the chosen draft to an MP4 Blob (H.264 when the device can, audio copied). */
export async function exportVideo(A, plan, aspect, onProgress = () => {}) {
  const { mp4 } = A;
  const [ow, oh] = outputSize(aspect, mp4.W, mp4.H);
  const { mux, cfg } = await pickEncoder(ow, oh, mp4.fps);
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
  await decodeAll(mp4, async (i, frame) => {
    const k = Math.min(i, plan.cx.length - 1);
    drawCrop(ctx, frame, D, mp4.W, mp4.H, { cx: plan.cx[k], cy: plan.cy[k], w: plan.w[k], h: plan.h[k] }, ow, oh);
    const vf = new VideoFrame(cv, { timestamp: frame.timestamp, duration: frame.duration ?? Math.round(1e6 / mp4.fps) });
    frame.close();
    enc.encode(vf, { keyFrame: i % gop === 0 });
    vf.close();
    while (enc.encodeQueueSize > 4) { if (encErr) throw encErr; await new Promise((r) => setTimeout(r, 5)); }
    onProgress({ frac: (i + 1) / mp4.nFrames, fps: (i + 1) / ((performance.now() - t0) / 1000) });
  });
  await enc.flush();
  if (encErr) throw encErr;
  enc.close();
  await copyAudio(mp4, muxer);
  muxer.finalize();
  return { blob: new Blob([target.buffer], { type: "video/mp4" }), ms: performance.now() - t0, codec: cfg.codec, hw: cfg.hardwareAcceleration, width: ow, height: oh };
}

export { aspectNum, outputSize };
