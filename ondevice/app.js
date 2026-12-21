import { loadRuntime, analyze, prepareDrafts, planOne, dropBackground, warmPlanner, layoutPlan, drawCrop, exportVideo, outputSize, coverage } from "./pipeline.js";
import { displayTransform } from "./media.js";

const $ = (id) => document.getElementById(id);
const S = { file: null, A: null, targets: [], aspect: "9:16", framing: "normal", layout: "fill", draft: "mid", cur: null, plans: null, result: null, report: {}, playing: false,
  cache: new Map(), busy: false, seq: 0, exporting: false };
const CUT_WARN = 0.9;      // warn when the targets are fully in the picture in fewer analysed frames than this
const PALETTE = ["#4287f5", "#f55742", "#42f587", "#f5d742", "#c842f5", "#42e6f5", "#f542b4", "#9aa2af", "#78c83c", "#ff8c00"];
const color = (id) => PALETTE[(id - 1) % PALETTE.length];
const fmt = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`);
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

const roundAll = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Math.round(v)]));
// long jobs die when the phone screen turns off; best effort, unsupported browsers just skip it
let wake = null;
async function keepAwake() { try { wake = await navigator.wakeLock?.request("screen"); } catch { wake = null; } }
function releaseAwake() { wake?.release().catch(() => {}); wake = null; }

function setProgress(bar, st, frac, text) { $(bar).style.width = `${Math.round(Math.min(1, frac) * 100)}%`; $(st).textContent = text; }
function showErr(id, e) { const el = $(id); el.hidden = false; el.textContent = `문제가 생겼어요: ${e && e.message || e}`; console.error(e); }

// ---------------------------------------------------------------- device checks
async function checkDevice() {
  const gpu = !!(navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
  $("c-gpu").innerHTML = gpu ? '<span class="yes">있음</span>' : '<span class="no">없음 (CPU로 느리게 동작)</span>';
  const wc = typeof VideoDecoder !== "undefined" && typeof VideoEncoder !== "undefined";
  $("c-codecs").innerHTML = wc ? '<span class="yes">지원</span>' : '<span class="no">미지원 (이 브라우저에선 안 돼요)</span>';
  let h264 = "미지원";
  if (wc) {
    const s = await VideoEncoder.isConfigSupported({ codec: "avc1.640028", width: 1080, height: 1920, bitrate: 8e6, framerate: 30, hardwareAcceleration: "prefer-hardware", avc: { format: "avc" } }).catch(() => ({ supported: false }));
    h264 = s.supported ? "지원" : "미지원";
  }
  $("c-h264").innerHTML = h264 === "지원" ? '<span class="yes">지원</span>' : '<span class="no">미지원 (다른 코덱으로 저장)</span>';
  S.report.device = { webgpu: gpu, webcodecs: wc, h264Encoder: h264 === "지원", ua: navigator.userAgent, cores: navigator.hardwareConcurrency, memoryGB: navigator.deviceMemory ?? null };
  renderReport();
  // start fetching the runtime in the background so analysis starts faster
  loadRuntime((s) => { if (!S.file) $("st1").textContent = s; }).then((rt) => {
    S.report.runtime = { backend: rt.backend, threads: rt.threads, inputSize: rt.size, crossOriginIsolated: rt.isolated, gpuError: rt.gpuError, loadMs: Math.round(rt.loadMs), warmupMs: Math.round(rt.warmupMs) };
    if (!S.file) $("st1").textContent = `준비 완료 (${rt.backend === "webgpu" ? "GPU" : "CPU"})`;
    warmPlanner();
    renderReport();
  }).catch((e) => showErr("err1", e));
}

// ---------------------------------------------------------------- analysis
$("file").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  S.file = f; S.A = null; S.result = null; S.seq++; setBusy(false);
  ["s-target", "s-draft", "s-export"].forEach((id) => ($(id).hidden = true));
  $("err1").hidden = true;
  $("fileinfo").textContent = `${f.name} · ${(f.size / 1e6).toFixed(1)}MB`;
  await keepAwake();
  try {
    const A = await analyze(f, ({ stage, frac, fps }) => setProgress("bar1", "st1", frac, fps ? `${stage} ${Math.round(frac * 100)}% · 초당 ${fps.toFixed(1)}프레임 분석` : stage));
    S.A = A; S.cache = new Map(); S.plans = null; S.cur = null;
    const big = A.identities.filter((i) => i.presence >= 0.03);
    S.targets = A.autoTargets.slice();
    const vidS = A.mp4.duration;
    S.report.video = { size: `${A.mp4.W}x${A.mp4.H}`, codec: A.mp4.codec, rotation: A.mp4.rotation, fps: +A.mp4.fps.toFixed(2), seconds: +vidS.toFixed(1), frames: A.mp4.nFrames };
    S.report.analysis = {
      backend: A.backend, totalMs: Math.round(A.timing.analyzeMs), msPerVideoSecond: Math.round(A.timing.analyzeMs / vidS),
      breakdownMs: roundAll(A.timing.breakdownMs),
      inferMsPerFrame: +A.timing.inferMsPerFrame.toFixed(1), analysedFrames: A.timing.nInfer, identityMs: Math.round(A.timing.resolveMs),
      trackerIds: A.report.trackerIds, people: big.length, autoTargets: A.autoTargets,
    };
    setProgress("bar1", "st1", 1, `분석 완료 · ${fmt(A.timing.analyzeMs)} (영상 ${vidS.toFixed(0)}초) · ${big.length}명 찾음`);
    if (big.length > 3) S.targets = [];        // groups: let the dancer choose who to follow
    $("src").src = URL.createObjectURL(f);
    setupPicker();
    $("s-target").hidden = false;
    if (S.targets.length) planAndShow(); else $("targetHint").textContent = `사람이 ${big.length}명이에요. 따라갈 사람(1~2명)을 탭해서 골라주세요.`;
  } catch (e) { showErr("err1", e); }
  releaseAwake();
  renderReport();
});

// ---------------------------------------------------------------- target picker
function setupPicker() {
  const A = S.A, big = new Set(A.identities.filter((i) => i.presence >= 0.03).map((i) => i.id));
  // the stored thumbnail where most people are visible
  let best = A.thumbs[0], bestN = -1;
  for (const th of A.thumbs) {
    const n = new Set(A.dets.map((d, r) => (d.frame === th.frame && big.has(A.ident[r]) ? A.ident[r] : -1)).filter((x) => x > 0)).size;
    if (n > bestN) { best = th; bestN = n; }
  }
  S.pick = best;
  drawPicker();
  const chips = $("chips"); chips.innerHTML = "";
  for (const i of A.identities.filter((x) => big.has(x.id))) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.dataset.id = i.id;
    b.textContent = `#${i.id} · ${Math.round(i.presence * 100)}%`;
    b.addEventListener("click", () => toggleTarget(i.id));
    chips.appendChild(b);
  }
  syncChips();
}
function pickerBoxes() {
  const A = S.A, lb = A.lb, k = 640 / lb.size;
  return A.dets.map((d, r) => ({ d, id: A.ident[r] })).filter((x) => x.d.frame === S.pick.frame && x.id > 0)
    .map(({ d, id }) => ({ id, b: d.box.map((v, j) => (v * lb.r + (j % 2 ? lb.top : lb.left)) * k) }));
}
function drawPicker() {
  const cv = $("picker"), ctx = cv.getContext("2d");
  ctx.drawImage(S.pick.bitmap, 0, 0, 640, 640);
  for (const { id, b } of pickerBoxes()) {
    const on = S.targets.includes(id);
    ctx.lineWidth = on ? 5 : 2; ctx.strokeStyle = on ? "#ff4d6d" : "rgba(255,255,255,.75)";
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    ctx.font = "bold 22px sans-serif"; ctx.fillStyle = on ? "#ff4d6d" : "#fff";
    ctx.fillText(`#${id}`, b[0] + 4, b[1] + 24);
  }
}
$("picker").addEventListener("click", (ev) => {
  if (!S.A) return;
  const r = ev.target.getBoundingClientRect(), x = ((ev.clientX - r.left) / r.width) * 640, y = ((ev.clientY - r.top) / r.height) * 640;
  const hits = pickerBoxes().filter(({ b }) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]).sort((a, c) => (a.b[2] - a.b[0]) * (a.b[3] - a.b[1]) - (c.b[2] - c.b[0]) * (c.b[3] - c.b[1]));
  if (hits.length) toggleTarget(hits[0].id);
});
function toggleTarget(id) {
  S.targets = S.targets.includes(id) ? S.targets.filter((x) => x !== id) : [...S.targets, id];
  drawPicker(); syncChips();
  if (S.targets.length) planAndShow();
  else { S.seq++; setBusy(false); ["s-draft", "s-export"].forEach((x) => ($(x).hidden = true)); }
}
function syncChips() { document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", S.targets.includes(+c.dataset.id))); }

// ---------------------------------------------------------------- drafts + preview
// "orig" = the source's own display ratio
const aspectOf = () => (S.aspect === "orig" ? `${S.A.mp4.W}:${S.A.mp4.H}` : S.aspect);
const aspectTag = () => (S.aspect === "orig" ? "orig" : S.aspect.replace(":", "x"));
// the options that shape the current layout: fit ignores size and movement, a still camera ignores movement
const applies = () => ({ framing: S.layout !== "fit", draft: S.layout === "fill" });
function optionTags() {
  const o = { aspect: aspectOf(), layout: S.layout }, on = applies();
  if (on.framing) o.framing = S.framing;
  if (on.draft) o.draft = S.draft;
  return o;
}
const fileTag = () => [aspectTag(), S.layout, ...(applies().framing ? [S.framing] : []), ...(applies().draft ? [S.draft] : [])].join("_");
function syncControls() {
  const on = applies(), groups = [["segAspect", "aspect", true], ["segLayout", "layout", true], ["segFraming", "framing", on.framing], ["segDraft", "draft", on.draft]];
  for (const [id, key, used] of groups) {
    // a group the layout does not use shows no choice at all (its value comes back with the layout)
    $(id).querySelectorAll("button").forEach((b) => { b.disabled = S.busy || !used; b.setAttribute("aria-pressed", used && b.dataset.v === S[key]); });
  }
  $("na-framing").hidden = on.framing; $("na-draft").hidden = on.draft;
  $("busy").hidden = !S.busy; $("s-draft").setAttribute("aria-busy", S.busy);
  $("exportBtn").disabled = S.busy || S.exporting;
}
function setBusy(on) { S.busy = on; syncControls(); }
function curPlan() {
  const P = S.plans;
  S.cur = layoutPlan(P.drafts[S.draft] || null, S.layout, aspectOf(), S.A.mp4.W, S.A.mp4.H, P);
}
const planKey = () => `${S.targets.join(",")}|${aspectOf()}|${S.framing}`;
function remember(key, P) { S.cache.set(key, P); if (S.cache.size > 24) S.cache.delete(S.cache.keys().next().value); }
// let the browser paint the busy state first (the timer covers a hidden tab, where no frames come)
const yieldToPaint = () => new Promise((r) => { requestAnimationFrame(() => setTimeout(r, 0)); setTimeout(r, 150); });
async function planAndShow() {
  const seq = ++S.seq, A = S.A, t0 = performance.now(), key = planKey();
  $("origRatio").textContent = `${(A.mp4.W / A.mp4.H).toFixed(2)} : 1`;
  $("segAspect").querySelector('[data-v="orig"] i').style.setProperty("--a", (A.mp4.W / A.mp4.H).toFixed(4));
  let P = S.cache.get(key);
  // only "fill" needs a draft (LP solves, in the planning worker); fit / center only need the cheap part
  if (!P || (S.layout === "fill" && !P.drafts[S.draft])) {
    setBusy(true); dropBackground();
    await yieldToPaint();
    if (seq !== S.seq || S.A !== A) return;          // a newer choice took over
  }
  const tc = performance.now();
  try {
    if (!P) { P = prepareDrafts(A, S.targets, aspectOf(), null, S.framing); remember(key, P); }
    if (S.layout === "fill" && !P.drafts[S.draft]) await planOne(A, P, S.draft);
  } catch (e) { if (seq === S.seq) { setBusy(false); showErr("err2", e); } return; }
  if (seq !== S.seq || S.A !== A) return;
  S.plans = P; curPlan();
  const cov = coverage(P.union, A.sampleFrames, S.cur);
  S.report.planning = { ...optionTags(), targets: S.targets, zoom: +P.zoom.toFixed(2), computeMs: Math.round(performance.now() - tc),
    tapToPreviewMs: 0, draftsPlanned: Object.keys(P.drafts), fullyVisible: +cov.inside.toFixed(3) };
  setBusy(false);
  $("s-draft").hidden = false; $("s-export").hidden = false;
  sizePreview(); drawPreview(); showCutNote(cov);
  S.report.planning.tapToPreviewMs = Math.round(performance.now() - t0);
  renderReport();
  // the other movement drafts in the background (only where a worker can do it without freezing the page),
  // so trying 적게 / 보통 / 많이 is instant
  if (S.layout === "fill") for (const d of ["mid", "high", "low"]) planOne(A, P, d, { background: true }).catch(() => {});
}
// warn when this choice cuts the followed people in many scenes (e.g. a portrait video in 16:9 fill)
function showCutNote(cov) {
  const bad = S.layout !== "fit" && cov.n > 0 && cov.inside < CUT_WARN;
  $("cutNote").hidden = !bad;
  if (!bad) return;
  const where = cov.vertical >= 2 * cov.horizontal ? "머리·발이" : cov.horizontal >= 2 * cov.vertical ? "양옆이" : "사람이";
  $("cutText").textContent = `이 비율에선 ${where} 잘려요 (전신이 다 보이는 장면 ${Math.round(cov.inside * 100)}%)`;
}
$("toFit").addEventListener("click", () => { if (S.busy) return; S.layout = "fit"; planAndShow(); });
function seg(id, key) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || !S.A || !S.targets.length) return;
    S[key] = b.dataset.v; planAndShow();
  });
}
seg("segDraft", "draft");
seg("segLayout", "layout");
seg("segAspect", "aspect");
seg("segFraming", "framing");
function sizePreview() {
  const [ow, oh] = outputSize(aspectOf(), S.A.mp4.W, S.A.mp4.H), s = Math.min(1, 720 / oh);
  $("preview").width = Math.round(ow * s); $("preview").height = Math.round(oh * s);
}
function drawPreview() {
  const v = $("src"), A = S.A; if (!A || !S.cur || !v.videoWidth) return;
  const plan = S.cur, i = Math.min(Math.round(v.currentTime * A.mp4.fps), plan.cx.length - 1);
  const cv = $("preview"), ctx = cv.getContext("2d");
  // <video> already shows the display orientation in current browsers; fall back to rotating it
  const D = v.videoWidth === A.mp4.W ? [1, 0, 0, 1, 0, 0] : displayTransform(A.mp4);
  drawCrop(ctx, v, D, A.mp4.W, A.mp4.H, { cx: plan.cx[i], cy: plan.cy[i], w: plan.w[i], h: plan.h[i] }, cv.width, cv.height);
  $("ptime").textContent = `${mmss(v.currentTime)} / ${mmss(A.mp4.duration)}`;
}
$("src").addEventListener("loadeddata", drawPreview);
$("src").addEventListener("seeked", drawPreview);
$("play").addEventListener("click", async () => {
  const v = $("src");
  if (S.playing) { v.pause(); S.playing = false; $("play").textContent = "▶ 재생"; return; }
  v.muted = false;
  try { await v.play(); } catch { v.muted = true; await v.play(); }
  S.playing = true; $("play").textContent = "❚❚ 멈춤";
  const loop = () => { if (!S.playing) return; drawPreview(); if (v.ended) { S.playing = false; $("play").textContent = "▶ 재생"; return; } requestAnimationFrame(loop); };
  loop();
});

// ---------------------------------------------------------------- export + save
$("exportBtn").addEventListener("click", async () => {
  if (!S.A || !S.plans || S.busy) return;
  $("err2").hidden = true; $("saveBtn").hidden = true; $("resultStage").hidden = true;
  S.exporting = true; syncControls();
  const tags = optionTags(), name = `${(S.file.name || "dance").replace(/\.[^.]+$/, "")}_${fileTag()}.mp4`;
  if (S.playing) $("play").click();
  await keepAwake();
  try {
    const R = await exportVideo(S.A, S.cur, aspectOf(), ({ frac, fps }) => setProgress("bar2", "st2", frac, `만드는 중 ${Math.round(frac * 100)}% · 초당 ${fps.toFixed(0)}프레임`));
    S.result = R; R.name = name;
    S.report.export = { ...tags, size: `${R.width}x${R.height}`, codec: R.codec, hw: R.hw, latency: R.latency, breakdownMs: roundAll(R.breakdownMs), totalMs: Math.round(R.ms), msPerVideoSecond: Math.round(R.ms / S.A.mp4.duration), mb: +(R.blob.size / 1e6).toFixed(1) };
    setProgress("bar2", "st2", 1, `완료 · ${fmt(R.ms)} · ${R.width}×${R.height} · ${(R.blob.size / 1e6).toFixed(1)}MB`);
    $("result").src = URL.createObjectURL(R.blob);
    $("resultStage").hidden = false; $("saveBtn").hidden = false;
  } catch (e) { showErr("err2", e); }
  releaseAwake();
  S.exporting = false; syncControls();
  renderReport();
});
$("saveBtn").addEventListener("click", async () => {
  if (!S.result) return;
  const name = S.result.name;               // the options of the exported video, not the ones chosen since
  const dl = window.claude?.use ? await window.claude.use("downloads").catch(() => null) : null;
  if (dl) {
    try { await dl.save({ filename: name, data: S.result.blob }); $("st2").textContent = "저장했어요"; }
    catch (e) { $("st2").textContent = e.code === "declined" ? "저장을 취소했어요" : `저장하지 못했어요 (${e.code || e.message})`; }
    return;
  }
  const a = document.createElement("a");           // outside the claude.ai viewer (local testing)
  a.href = URL.createObjectURL(S.result.blob); a.download = name; a.click();
});

// ---------------------------------------------------------------- report
function renderReport() { $("report").textContent = JSON.stringify(S.report, null, 2); }
$("copyBtn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("report").textContent); $("copyBtn").textContent = "복사했어요"; }
  catch { const r = document.createRange(); r.selectNodeContents($("report")); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); $("copyBtn").textContent = "선택해 뒀어요. 길게 눌러 복사하세요"; }
  setTimeout(() => ($("copyBtn").textContent = "측정 결과 복사"), 2500);
});

window.__vt = S;           // for automated tests
checkDevice();
