// Step 3 editing tools, like a phone video editor: seek bar + frame step, trim ("여기부터" /
// "여기까지"), and beat-synced effects ("박자 효과": automatic zoom punches / tilts on the music's
// beats, plus manual add / remove at the current frame). The draft camera itself is never changed:
// effects are baked into a copy for preview and export (core/effects.js).

import { musicBeats, beatMarkers, SR } from "./core/beats.js";
import { applyEffects, danceEnergy, snap, TIER_STRENGTH } from "./core/effects.js";
import { targetBoxes } from "./core/camera.js";
import { interp } from "./core/util.js";
import { decodeAudioMono } from "./audio.js";

const $ = (id) => document.getElementById(id);
let S = null, H = null;              // app state, hooks {redraw, replan, report}
const STRIP_SECONDS = 8;            // visible span of the beat strip around the current time
const REMOVE_TOL = 0.5;             // s, "여기 효과 빼기" removes the nearest effect this close

const fps = () => S.A.mp4.fps;
const dur = () => S.A.mp4.duration;
const keyOf = (t) => Math.round(t * 1000);
export function clock(t) {
  const d = Math.max(0, Math.round(t * 10)), m = Math.floor(d / 600);
  return `${m}:${((d % 600) / 10).toFixed(1).padStart(4, "0")}`;
}
/** frame shown by the <video> at time t (the latest frame starting at or before t) */
export function frameAt(t) { return Math.min(S.A.mp4.nFrames - 1, Math.max(0, Math.floor(t * fps() + 1e-3))); }
/** trimmed frame range [i0, i1) */
export function trimFrames() {
  const n = S.A.mp4.nFrames;
  return [Math.max(0, Math.round(S.trim.a * fps())), Math.min(n, Math.round(S.trim.b * fps()))];
}

export function initEdit(state, hooks) {
  S = state; H = hooks;
  S.trim = null; S.fx = null; S.beats = null;
  wire();
}

/** a new video was analysed: full range, no effects, start finding the beats */
export function onAnalysed() {
  S.trim = { a: 0, b: dur() };
  S.A.range = null;
  S.fx = { auto: "none", strength: "mid", kind: "punch", add: new Map(), del: new Set(), ver: 0 };
  S.beats = null; S.marks = []; S.energy = null; S.view = null;
  S.report.trim = null; S.report.beats = null; S.report.effects = null;
  $("seek").max = String(dur());
  for (const [id, v] of [["segFxAuto", "none"], ["segFxStrength", "mid"], ["segFxKind", "punch"]])
    $(id).querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === v));
  trimLabel();
  report();
  findBeats(S.A);
}

// ---------------------------------------------------------------- beats
async function findBeats(A) {
  const block = $("fxBlock");
  if (!A.mp4.audio) { block.hidden = true; S.report.beats = { audio: false }; H.report(); return; }
  block.hidden = false; setFxEnabled(false);
  $("fxInfo").textContent = "박자 찾는 중…";
  const t0 = performance.now();
  try {
    const au = await decodeAudioMono(A.mp4, SR);
    if (S.A !== A) return;
    if (!au) throw new Error("이 브라우저가 소리를 풀지 못했어요");
    const r = await beatsOffThread(au.y);
    if (S.A !== A) return;
    S.beats = r.beats;
    S.report.beats = { tempo: +r.beats.tempo.toFixed(1), n: r.beats.times.length, decoder: au.path, worker: r.worker, audioMs: Math.round(au.ms), decodeMs: Math.round(au.decodeMs), resampleMs: Math.round(au.resampleMs), primingDroppedMs: au.droppedMs, decoderDroppedMs: au.decoderMissingMs, beatMs: Math.round(r.ms), totalMs: Math.round(performance.now() - t0) };
    if (!r.beats.times.length) throw new Error("박자를 찾지 못했어요");
    setFxEnabled(true);
    changed();
  } catch (e) {
    if (S.A !== A) return;
    S.beats = null;
    S.report.beats = { error: String(e && e.message || e).slice(0, 120) };
    $("fxInfo").textContent = `박자 효과를 쓸 수 없어요 (${e && e.message || e})`;
    setFxEnabled(false);
    H.report();
  }
}

function beatsOffThread(y) {
  const inline = () => { const t = performance.now(); const beats = musicBeats(y); return { beats, ms: performance.now() - t, worker: false }; };
  let w;
  try { w = new Worker(new URL("./beats_worker.js", import.meta.url), { type: "module" }); } catch { return Promise.resolve(inline()); }
  return new Promise((res) => {
    const done = (v) => { w.terminate(); res(v); };
    w.onmessage = (e) => (e.data.ok ? done({ beats: e.data.beats, ms: e.data.ms, worker: true }) : done(inline()));
    w.onerror = (e) => { e.preventDefault?.(); done(inline()); };
    w.postMessage(y);
  });
}

function setFxEnabled(on) {
  $("fxBlock").querySelectorAll("button").forEach((b) => (b.disabled = !on));
}

// ---------------------------------------------------------------- effect list + baked plan
/** current effects inside the trim: automatic picks + manual adds - manual removals */
export function effects() {
  if (!S.beats || !S.fx) return [];
  const { a, b } = S.trim;
  const tk = S.targets.join(",");
  if (!S.energy || S.energy.key !== tk) {
    const A = S.A;
    S.energy = { key: tk, at: danceEnergy(A.dets, A.ident, S.targets, A.sampleFrames, A.mp4.fps) };
  }
  S.marks = beatMarkers(S.beats, { start: a, end: b, energyAt: S.energy.at });
  const minTier = { none: 9, strong: 2, every: 1 }[S.fx.auto];
  const m = new Map();
  for (const mk of S.marks) if (mk.tier >= minTier && !S.fx.del.has(keyOf(mk.t))) m.set(keyOf(mk.t), { t: mk.t, tier: mk.tier });
  for (const [k, t] of S.fx.add) {
    if (t < a || t > b || m.has(k)) continue;
    const near = S.marks.find((x) => Math.abs(x.t - t) < 1e-3);
    m.set(k, { t, tier: near ? near.tier : 2 });
  }
  return [...m.values()].sort((p, q) => p.t - q.t)
    .map((e) => ({ t: e.t, tier: e.tier, type: S.fx.kind, strength: S.fx.strength === "tier" ? TIER_STRENGTH[e.tier] : S.fx.strength }));
}

/** per-frame union box of the targets (what the effects keep in view), for plans that carry none
 * (e.g. a still or fit layout built without a draft) */
function subjectFor() {
  const key = S.targets.join(",");
  if (S.subj && S.subj.A === S.A && S.subj.key === key) return S.subj.box;
  const A = S.A, fps = A.mp4.fps, n = A.mp4.nFrames;
  const U = targetBoxes(A.dets, A.ident, S.targets, A.sampleFrames, fps);
  const ok = []; A.sampleFrames.forEach((f, s) => { if (!Number.isNaN(U[0][s])) ok.push(s); });
  const t = Float64Array.from({ length: n }, (_, i) => i / fps), st = ok.map((s) => A.sampleFrames[s] / fps);
  const box = ok.length ? U.map((col) => interp(t, st, ok.map((s) => col[s]))) : null;
  S.subj = { A, key, box };
  return box;
}

/** the plan to show / export: the chosen draft with the effects baked in (cached) */
export function view() {
  if (!S.cur) return null;
  if (!S.fx || !S.beats) return S.cur;
  const v = S.view;
  if (v && v.base === S.cur && v.ver === S.fx.ver && v.targets === S.targets.join(",")) return v.plan;
  const list = effects();
  const base = !list.length || S.cur.subject ? S.cur : { ...S.cur, subject: subjectFor() };
  const plan = list.length ? applyEffects(base, list, { fps: fps(), W: S.A.mp4.W, H: S.A.mp4.H }) : S.cur;
  S.view = { base: S.cur, ver: S.fx.ver, targets: S.targets.join(","), plan, list };
  report(); fxInfo();
  return plan;
}

function changed() { if (S.fx) S.fx.ver++; S.view = null; view(); fxInfo(); H.redraw(); }

function fxInfo() {
  if (!S.beats) return;
  const { a, b } = S.trim, nb = S.beats.times.filter((t) => t >= a && t <= b).length, n = S.view ? S.view.list.length : 0;
  $("fxInfo").textContent = `${Math.round(S.beats.tempo)} BPM · 박자 ${nb}개 · 효과 ${n}개`;
}

function report() {
  if (!S.trim) return;
  const [i0, i1] = trimFrames();
  S.report.trim = { start: +S.trim.a.toFixed(2), end: +S.trim.b.toFixed(2), seconds: +(S.trim.b - S.trim.a).toFixed(2), frames: i1 - i0 };
  if (S.fx && S.beats) {
    const list = S.view ? S.view.list : [];
    S.report.effects = { auto: S.fx.auto, strength: S.fx.strength, kind: S.fx.kind, count: list.length, manualAdd: S.fx.add.size, manualRemove: S.fx.del.size };
  }
  H.report();
}

/** extra fields for the export report */
export function exportInfo() {
  report();
  return { trim: S.report.trim, effects: S.view && S.beats ? S.view.list.length : 0 };
}

// ---------------------------------------------------------------- seek / frame step / trim
function seekTo(t) {
  const v = $("src");
  if (S.playing) $("play").click();
  v.currentTime = Math.min(Math.max(t, 0), Math.max(0, dur() - 0.5 / fps()));
}
function seekFrame(i) { seekTo((Math.min(Math.max(i, 0), S.A.mp4.nFrames - 1) + 0.25) / fps()); }

/** before ▶: start inside the trim */
export function beforePlay(v) {
  if (!S.trim) return;
  if (v.currentTime < S.trim.a - 1e-3 || v.currentTime >= S.trim.b - 1.5 / fps()) v.currentTime = S.trim.a + 0.25 / fps();
}
/** while playing: true once the trim end is reached (the caller stops) */
export function pastEnd(v) { return !!S.trim && v.currentTime >= S.trim.b - 0.5 / fps(); }

let sliding = false;
/** called after each preview frame */
export function onDraw(t) {
  if (!S.A) return;
  if (!sliding) $("seek").value = String(t);
  $("ptime").textContent = `${clock(t)} / ${clock(dur())}`;
  drawStrip(t);
}

function trimLabel() {
  const { a, b } = S.trim, full = a <= 1e-3 && b >= dur() - 1e-3;
  $("trimLabel").textContent = `${clock(a)} – ${clock(b)} (${(b - a).toFixed(1)}초)${full ? " · 전체" : ""}`;
  $("trimReset").disabled = full;
}

function setTrim(a, b) {
  S.trim = { a, b };
  const [i0, i1] = trimFrames();
  S.A.range = a <= 1e-3 && b >= dur() - 1e-3 ? null : [i0, i1];   // auto zoom from the kept part only
  trimLabel();
  if (S.fx) S.fx.ver++;
  S.view = null;
  H.replan();
  report();
}

// ---------------------------------------------------------------- beat strip
function drawStrip(t) {
  const cv = $("beatStrip");
  if ($("fxBlock").hidden || !cv.clientWidth) return;
  const dpr = Math.min(2, devicePixelRatio || 1), cw = Math.round(cv.clientWidth * dpr), ch = Math.round(cv.clientHeight * dpr);
  if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
  const ctx = cv.getContext("2d"), css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue("--ink").trim() || "#15171c", accent = css.getPropertyValue("--accent").trim() || "#e2335a";
  const muted = css.getPropertyValue("--muted").trim() || "#5d6573";
  const pps = cw / STRIP_SECONDS, x = (u) => cw / 2 + (u - t) * pps;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  // outside the clip / trimmed out
  ctx.fillStyle = "rgba(128,128,128,0.28)";
  const shade = (u0, u1) => { const x0 = Math.max(0, x(u0)), x1 = Math.min(cw, x(u1)); if (x1 > x0) ctx.fillRect(x0, 0, x1 - x0, ch); };
  shade(t - STRIP_SECONDS, 0); shade(dur(), t + STRIP_SECONDS);
  if (S.trim) { shade(0, S.trim.a); shade(S.trim.b, dur()); }
  // seconds
  ctx.fillStyle = muted; ctx.font = `${10 * dpr}px ui-monospace, monospace`; ctx.textBaseline = "bottom";
  for (let s = Math.ceil(t - STRIP_SECONDS / 2); s <= t + STRIP_SECONDS / 2; s++) {
    if (s < 0 || s > dur()) continue;
    ctx.fillRect(x(s), ch - 4 * dpr, dpr, 4 * dpr);
    if (s % 2 === 0) ctx.fillText(clock(s).replace(/\.0$/, ""), x(s) + 2 * dpr, ch - 1);
  }
  // beats: tick height and opacity by strength
  if (S.beats) {
    const base = ch - 16 * dpr, top = 16 * dpr;
    S.beats.times.forEach((u, k) => {
      const px = x(u); if (px < -4 || px > cw + 4) return;
      const s = Math.min(S.beats.strength[k], 1);
      ctx.globalAlpha = 0.2 + 0.8 * s;
      ctx.fillStyle = ink;
      const hh = (base - top) * (0.35 + 0.65 * s);
      ctx.fillRect(px - dpr, base - hh, 2 * dpr, hh);
    });
    ctx.globalAlpha = 1;
    // effects
    const list = S.view ? S.view.list : [];
    ctx.fillStyle = accent; ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const e of list) {
      const px = x(e.t); if (px < -10 || px > cw + 10) continue;
      const sz = { light: 11, mid: 14, strong: 17 }[e.strength] || 14;
      ctx.font = `${sz * dpr}px sans-serif`;
      ctx.fillText(e.type === "both" ? "✦" : "★", px, 0);
    }
    ctx.textAlign = "start";
  }
  // current time
  ctx.fillStyle = accent;
  ctx.fillRect(cw / 2 - dpr, 0, 2 * dpr, ch);
}

function stripTime(ev, t0, x0) {
  const cv = $("beatStrip"), r = cv.getBoundingClientRect();
  const pps = r.width / STRIP_SECONDS;
  return x0 === undefined ? t0 + (ev.clientX - r.left - r.width / 2) / pps : t0 - (ev.clientX - x0) / pps;
}

// ---------------------------------------------------------------- wiring
function seg(id, key) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || !S.fx) return;
    $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    S.fx[key] = b.dataset.v;
    changed();
  });
}

function toast(msg) { $("fxMsg").textContent = msg; clearTimeout(toast.t); toast.t = setTimeout(() => ($("fxMsg").textContent = ""), 2500); }

function wire() {
  const v = $("src");
  const sl = $("seek");
  sl.addEventListener("pointerdown", () => (sliding = true));
  sl.addEventListener("input", () => { sliding = true; seekTo(+sl.value); });
  sl.addEventListener("change", () => { sliding = false; });
  window.addEventListener("pointerup", () => (sliding = false));
  $("prevF").addEventListener("click", () => S.A && seekFrame(frameAt(v.currentTime) - 1));
  $("nextF").addEventListener("click", () => S.A && seekFrame(frameAt(v.currentTime) + 1));
  $("back1s").addEventListener("click", () => S.A && seekTo(v.currentTime - 1));
  $("fwd1s").addEventListener("click", () => S.A && seekTo(v.currentTime + 1));

  $("trimA").addEventListener("click", () => {
    if (!S.A) return;
    const a = frameAt(v.currentTime) / fps();
    setTrim(a, S.trim.b - a < 0.5 ? dur() : S.trim.b);
  });
  $("trimB").addEventListener("click", () => {
    if (!S.A) return;
    const b = Math.min(dur(), (frameAt(v.currentTime) + 1) / fps());
    setTrim(b - S.trim.a < 0.5 ? 0 : S.trim.a, b);
  });
  $("trimReset").addEventListener("click", () => S.A && setTrim(0, dur()));

  seg("segFxAuto", "auto"); seg("segFxStrength", "strength"); seg("segFxKind", "kind");
  $("fxAdd").addEventListener("click", () => {
    if (!S.beats) return;
    const t = frameAt(v.currentTime) / fps();
    if (t < S.trim.a || t > S.trim.b) { toast("잘라낸 부분이에요"); return; }
    const sn = snap(t, S.beats.times), k = keyOf(sn.t);
    if (S.view && S.view.list.some((e) => keyOf(e.t) === k)) { toast("이미 효과가 있어요"); return; }
    if (S.fx.del.has(k)) S.fx.del.delete(k); else S.fx.add.set(k, sn.t);
    toast(sn.snapped ? `박자(${clock(sn.t)})에 넣었어요` : `${clock(sn.t)}에 넣었어요 (가까운 박자 없음)`);
    changed();
  });
  $("fxDel").addEventListener("click", () => {
    if (!S.beats) return;
    const t = v.currentTime, list = S.view ? S.view.list : [];
    let best = null; for (const e of list) if (!best || Math.abs(e.t - t) < Math.abs(best.t - t)) best = e;
    if (!best || Math.abs(best.t - t) > REMOVE_TOL) { toast("근처에 효과가 없어요"); return; }
    const k = keyOf(best.t);
    S.fx.add.delete(k);
    if (S.marks.some((m) => keyOf(m.t) === k)) S.fx.del.add(k);
    toast(`${clock(best.t)} 효과를 뺐어요`);
    changed();
  });

  // beat strip: tap = go there, drag = scrub like a film strip
  const cv = $("beatStrip");
  let drag = null;
  cv.addEventListener("pointerdown", (e) => { if (!S.A) return; cv.setPointerCapture(e.pointerId); drag = { x0: e.clientX, t0: v.currentTime, moved: false }; });
  cv.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (Math.abs(e.clientX - drag.x0) > 4) drag.moved = true;
    if (drag.moved) seekTo(stripTime(e, drag.t0, drag.x0));
  });
  cv.addEventListener("pointerup", (e) => { if (drag && !drag.moved) seekTo(stripTime(e, drag.t0)); drag = null; });
  cv.addEventListener("pointercancel", () => (drag = null));
}
