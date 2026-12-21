import { loadRuntime, analyze, prepareDrafts, planOne, dropBackground, warmPlanner, layoutPlan, drawCrop, exportVideo, outputSize, coverage } from "./pipeline.js";
import { displayTransform } from "./media.js";
import * as edit from "./edit.js";

const $ = (id) => document.getElementById(id);
const S = { file: null, A: null, targets: [], aspect: "9:16", framing: "normal", layout: "fill", draft: "mid", cur: null, plans: null, result: null, report: {}, playing: false,
  cache: new Map(), busy: false, seq: 0, exporting: false, moreOpen: false };
// people list: chips shown at once / behind "더 보기" (below LIST_MIN = fragments, not listed at all)
const SHOW_MIN = 0.10, LIST_MIN = 0.03;
const CUT_WARN = 0.9;      // warn when the targets are fully in the picture in fewer analysed frames than this
const PALETTE = ["#4287f5", "#f55742", "#42f587", "#f5d742", "#c842f5", "#42e6f5", "#f542b4", "#9aa2af", "#78c83c", "#ff8c00"];
const color = (id) => PALETTE[(id - 1) % PALETTE.length];
const fmt = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`);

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
    S.A = A; S.cache = new Map(); S.plans = null; S.cur = null; S.moreOpen = false;
    const big = A.identities.filter((i) => i.presence >= LIST_MIN);
    const shown = peopleShown(big);
    S.targets = A.autoTargets.slice();
    const vidS = A.mp4.duration;
    S.report.video = { size: `${A.mp4.W}x${A.mp4.H}`, codec: A.mp4.codec, rotation: A.mp4.rotation, fps: +A.mp4.fps.toFixed(2), seconds: +vidS.toFixed(1), frames: A.mp4.nFrames };
    S.report.analysis = {
      backend: A.backend, totalMs: Math.round(A.timing.analyzeMs), msPerVideoSecond: Math.round(A.timing.analyzeMs / vidS),
      breakdownMs: roundAll(A.timing.breakdownMs),
      inferMsPerFrame: +A.timing.inferMsPerFrame.toFixed(1), analysedFrames: A.timing.nInfer, identityMs: Math.round(A.timing.resolveMs),
      trackerIds: A.report.trackerIds, people: big.length, peopleShown: shown.length, autoTargets: A.autoTargets,
    };
    setProgress("bar1", "st1", 1, `분석 완료 · ${fmt(A.timing.analyzeMs)} (영상 ${vidS.toFixed(0)}초) · ${shown.length}명 찾음`);
    if (big.length > 3) S.targets = [];        // groups: let the dancer choose who to follow
    $("src").src = URL.createObjectURL(f);
    edit.onAnalysed();
    setupPicker();
    $("s-target").hidden = false;
    $("targetHint").textContent = S.targets.length ? "사람을 탭하면 넣고 빼요. 자동으로 고른 사람이 표시돼 있어요."
      : `사람이 ${shown.length}명이에요. 따라갈 사람(1~2명)을 사진이나 아래 목록에서 탭해서 골라주세요.`;
    if (S.targets.length) planAndShow();
  } catch (e) { showErr("err1", e); }
  releaseAwake();
  renderReport();
});

// ---------------------------------------------------------------- target picker
// listed people (presence >= LIST_MIN) that get a chip right away; the rest wait behind "더 보기"
function peopleShown(listed) {
  const shown = listed.filter((i) => i.presence >= SHOW_MIN);
  return shown.length ? shown : [...listed].sort((a, b) => b.presence - a.presence).slice(0, 3);
}
function setupPicker() {
  const A = S.A, W = A.mp4.W, H = A.mp4.H;
  const listed = A.identities.filter((i) => i.presence >= LIST_MIN).sort((a, b) => b.presence - a.presence);
  S.listed = new Set(listed.map((i) => i.id)); S.shown = new Set(peopleShown(listed).map((i) => i.id));
  // the stored sample where most of the shown people are visible
  let best = A.thumbs[0], bestN = -1;
  for (const th of A.thumbs) {
    const n = new Set(A.dets.map((d, r) => (d.frame === th.frame && S.shown.has(A.ident[r]) ? A.ident[r] : -1)).filter((x) => x > 0)).size;
    if (n > bestN) { best = th; bestN = n; }
  }
  S.pick = best; S.pickImg = null;
  // the picture in the video's own shape (no letterbox), at most 1080 px on the long side
  const cv = $("picker"); S.pickK = Math.min(1, 1080 / Math.max(W, H));
  cv.width = Math.round(W * S.pickK); cv.height = Math.round(H * S.pickK);
  drawPicker();
  grabPickerFrame();
  const shots = bestShots(), chips = $("chips"); chips.innerHTML = "";
  for (const i of listed) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.dataset.id = i.id;
    b.setAttribute("aria-label", `${i.id}번 사람 (영상의 ${Math.round(i.presence * 100)}%에 나옴)`);
    const img = document.createElement("canvas"); img.width = 72; img.height = 96;
    if (shots.has(i.id)) drawShot(img, shots.get(i.id));        // else: plain grey card
    const t = document.createElement("span"); t.innerHTML = `#${i.id}<small>${Math.round(i.presence * 100)}%</small>`;
    b.append(img, t);
    b.addEventListener("click", () => toggleTarget(i.id));
    chips.appendChild(b);
  }
  if (listed.length > S.shown.size) {
    const m = document.createElement("button");
    m.type = "button"; m.id = "moreBtn"; m.className = "morebtn";
    m.addEventListener("click", () => { S.moreOpen = !S.moreOpen; syncChips(); });
    chips.appendChild(m);
  }
  syncChips();
}
// per identity: the stored sample (A.thumbs, 320x320 letterboxed) where its box is largest
function bestShots() {
  const A = S.A, byFrame = new Map(A.thumbs.map((t) => [t.frame, t])), best = new Map();
  A.dets.forEach((d, r) => {
    const id = A.ident[r], th = byFrame.get(d.frame);
    if (id <= 0 || !th) return;
    const h = d.box[3] - d.box[1];
    if (!best.has(id) || h > best.get(id).h) best.set(id, { th, box: d.box, h });
  });
  return best;
}
function drawShot(cv, { th, box }) {
  const lb = S.A.lb, s = th.bitmap.width / lb.size;
  const [x1, y1, x2, y2] = box.map((v, j) => (v * lb.r + (j % 2 ? lb.top : lb.left)) * s);
  const ch = Math.max((y2 - y1) * 1.12, ((x2 - x1) * 1.12 * cv.height) / cv.width), cw = (ch * cv.width) / cv.height;
  // clip the source rect to the bitmap ourselves (older Safari draws nothing for out-of-bounds rects)
  const sx = (x1 + x2) / 2 - cw / 2, sy = (y1 + y2) / 2 - ch / 2, k = cv.width / cw;
  const cx0 = Math.max(0, sx), cy0 = Math.max(0, sy), cx1 = Math.min(th.bitmap.width, sx + cw), cy1 = Math.min(th.bitmap.height, sy + ch);
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#727272"; ctx.fillRect(0, 0, cv.width, cv.height);
  if (cx1 > cx0 && cy1 > cy0) ctx.drawImage(th.bitmap, cx0, cy0, cx1 - cx0, cy1 - cy0, (cx0 - sx) * k, (cy0 - sy) * k, (cx1 - cx0) * k, (cy1 - cy0) * k);
}
// a sharper picker picture: the same frame from the video itself (the stored samples are 320 px)
async function grabPickerFrame() {
  const v = $("src"), A = S.A, pick = S.pick, t = (pick.frame + 0.5) / A.mp4.fps;
  const once = (ev) => new Promise((r) => v.addEventListener(ev, r, { once: true }));
  try {
    if (v.readyState < 2) await once("loadeddata");
    if (S.pick !== pick || S.playing) return;
    v.currentTime = t; await once("seeked");
    if (S.pick !== pick || Math.abs(v.currentTime - t) > 1 / A.mp4.fps) return;
    const cv = $("picker"), c = document.createElement("canvas"), ctx = c.getContext("2d");
    c.width = cv.width; c.height = cv.height;
    ctx.setTransform(S.pickK, 0, 0, S.pickK, 0, 0);
    ctx.transform(...(v.videoWidth === A.mp4.W ? [1, 0, 0, 1, 0, 0] : displayTransform(A.mp4)));
    ctx.drawImage(v, 0, 0);
    S.pickImg = c; drawPicker();
    if (!S.playing) v.currentTime = 0;              // the preview starts at the beginning
  } catch (e) { console.warn("picker frame", e); }
}
function pickerBoxes() {
  const A = S.A, k = S.pickK;
  return A.dets.map((d, r) => ({ d, id: A.ident[r] })).filter((x) => x.d.frame === S.pick.frame && S.listed.has(x.id))
    .map(({ d, id }) => ({ id, b: d.box.map((v) => v * k) }));
}
function drawPicker() {
  const cv = $("picker"), ctx = cv.getContext("2d"), lb = S.A.lb, bm = S.pick.bitmap, s = bm.width / lb.size;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (S.pickImg) ctx.drawImage(S.pickImg, 0, 0);
  else ctx.drawImage(bm, lb.left * s, lb.top * s, lb.nw * s, lb.nh * s, 0, 0, cv.width, cv.height);
  const u = cv.width / 360;                         // about one CSS px when the picture spans a phone screen
  ctx.font = `bold ${Math.round(13 * u)}px sans-serif`; ctx.textBaseline = "top";
  for (const { id, b } of pickerBoxes()) {
    const on = S.targets.includes(id);
    ctx.lineWidth = (on ? 3 : 1.25) * u; ctx.strokeStyle = on ? "#ff4d6d" : "rgba(255,255,255,.8)";
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    const label = `#${id}`, tw = ctx.measureText(label).width + 6 * u;
    ctx.fillStyle = on ? "#ff4d6d" : "rgba(0,0,0,.6)"; ctx.fillRect(b[0], b[1], tw, 17 * u);
    ctx.fillStyle = "#fff"; ctx.fillText(label, b[0] + 3 * u, b[1] + 2 * u);
  }
}
$("picker").addEventListener("click", (ev) => {
  if (!S.A) return;
  const cv = $("picker"), r = cv.getBoundingClientRect(), x = ((ev.clientX - r.left) / r.width) * cv.width, y = ((ev.clientY - r.top) / r.height) * cv.height;
  const hits = pickerBoxes().filter(({ b }) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]).sort((a, c) => (a.b[2] - a.b[0]) * (a.b[3] - a.b[1]) - (c.b[2] - c.b[0]) * (c.b[3] - c.b[1]));
  if (hits.length) toggleTarget(hits[0].id);
});
function toggleTarget(id) {
  S.targets = S.targets.includes(id) ? S.targets.filter((x) => x !== id) : [...S.targets, id];
  drawPicker(); syncChips();
  if (S.targets.length) planAndShow();
  else { S.seq++; setBusy(false); ["s-draft", "s-export"].forEach((x) => ($(x).hidden = true)); }
}
function syncChips() {
  document.querySelectorAll("#chips .chip").forEach((c) => {
    const id = +c.dataset.id, on = S.targets.includes(id);
    c.setAttribute("aria-pressed", on);
    c.hidden = !on && !S.moreOpen && !S.shown.has(id);      // a chosen person always keeps a visible chip
  });
  const m = $("moreBtn");
  if (m) m.textContent = S.moreOpen ? "접기" : `더 보기 (${S.listed.size - S.shown.size}명)`;
}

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
const planKey = () => `${S.targets.join(",")}|${aspectOf()}|${S.framing}|${S.A.range ? S.A.range.join("-") : ""}`;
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
  const cov = coverage(P.kept.union, P.kept.frames, S.cur);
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
  const plan = edit.view(), i = Math.min(edit.frameAt(v.currentTime), plan.cx.length - 1);
  const cv = $("preview"), ctx = cv.getContext("2d");
  // <video> already shows the display orientation in current browsers; fall back to rotating it
  const D = v.videoWidth === A.mp4.W ? [1, 0, 0, 1, 0, 0] : displayTransform(A.mp4);
  drawCrop(ctx, v, D, A.mp4.W, A.mp4.H, { cx: plan.cx[i], cy: plan.cy[i], w: plan.w[i], h: plan.h[i], angle: plan.angle ? plan.angle[i] : 0 }, cv.width, cv.height);
  edit.onDraw(v.currentTime);
}
$("src").addEventListener("loadeddata", drawPreview);
$("src").addEventListener("seeked", drawPreview);
$("play").addEventListener("click", async () => {
  const v = $("src");
  if (S.playing) { v.pause(); S.playing = false; $("play").textContent = "▶ 재생"; return; }
  v.muted = false;
  edit.beforePlay(v);
  try { await v.play(); } catch { v.muted = true; await v.play(); }
  S.playing = true; $("play").textContent = "❚❚ 멈춤";
  const loop = () => { if (!S.playing) return; drawPreview(); if (edit.pastEnd(v) && !v.paused) v.pause(); if (v.ended || v.paused) { S.playing = false; $("play").textContent = "▶ 재생"; return; } requestAnimationFrame(loop); };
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
    const R = await exportVideo(S.A, edit.view(), aspectOf(), ({ frac, fps }) => setProgress("bar2", "st2", frac, `만드는 중 ${Math.round(frac * 100)}% · 초당 ${fps.toFixed(0)}프레임`), { range: edit.trimFrames() });
    S.result = R; R.name = name;
    S.report.export = { ...tags, size: `${R.width}x${R.height}`, codec: R.codec, hw: R.hw, latency: R.latency, breakdownMs: roundAll(R.breakdownMs), totalMs: Math.round(R.ms), msPerVideoSecond: Math.round(R.ms / S.A.mp4.duration), mb: +(R.blob.size / 1e6).toFixed(1) };
    Object.assign(S.report.export, edit.exportInfo(), { frames: R.frames, seconds: +R.seconds.toFixed(2), msPerVideoSecond: Math.round(R.ms / R.seconds) });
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

edit.initEdit(S, { redraw: () => drawPreview(), replan: () => planAndShow(), report: () => renderReport() });
window.__vt = S;           // for automated tests
checkDevice();
