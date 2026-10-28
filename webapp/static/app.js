/* Dance reframe editor (MVP). No build step, no dependencies.
 *
 * Model: the edit document (doc) = keyframes (cx, cy, zoom) + effects (punch/tilt on beats).
 * - Base camera = keyframes interpolated with monotone cubic (same rule as vt/keyframes.py).
 * - Server /bake turns doc into per-frame crops incl. effects -> used for the preview.
 * - While the user drags, the preview shows the dragged crop directly; on release a keyframe is
 *   written at the playhead and the doc is re-baked + autosaved.
 */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const API = "/api";
const PPS = 60;                      // timeline pixels per second
const TIER_STRENGTH = { 3: "strong", 2: "mid", 1: "light", 0: "light" };
const STRENGTH_LABEL = { light: "약", mid: "중", strong: "강" };

const S = {
  pid: null, meta: null, aspect: "9:16", doc: null, baked: null, bakeSeq: 0,
  pending: null, playing: false, progScroll: false, dirty: false,
};

// ------------------------------------------------------------------ utils
async function api(path, opt = {}) {
  const r = await fetch(API + path, {
    credentials: "same-origin",
    headers: opt.body && !(opt.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opt,
  });
  if (r.status === 401) { show("login"); throw new Error("login"); }
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json();
}
function show(id) { $$(".screen").forEach((e) => e.classList.toggle("hidden", e.id !== id)); }
function toast(msg, ms = 1600) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}
function fmt(t) { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, "0")}`; }
function debounce(fn, ms) { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; }
const aspectNum = (a) => { const [x, y] = a.split(":").map(Number); return x / y; };
const akey = (a) => a.replace(":", "x");

// monotone cubic interpolation (Fritsch-Carlson) - mirrors vt/keyframes.py pchip()
function pchip(xs, ys, x) {
  const n = xs.length;
  if (n === 0) return 0;
  if (n === 1 || x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  const h = [], d = [];
  for (let i = 0; i < n - 1; i++) { h.push(xs[i + 1] - xs[i]); d.push((ys[i + 1] - ys[i]) / h[i]); }
  let k = 0;
  while (k < n - 2 && x >= xs[k + 1]) k++;
  const m = (i) => {
    if (i === 0) return d[0];
    if (i === n - 1) return d[n - 2];
    if (d[i - 1] * d[i] <= 0) return 0;
    const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
    return (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
  };
  const s = (x - xs[k]) / h[k];
  const h00 = (1 + 2 * s) * (1 - s) ** 2, h10 = s * (1 - s) ** 2, h01 = s * s * (3 - 2 * s), h11 = s * s * (s - 1);
  return h00 * ys[k] + h10 * h[k] * m(k) + h01 * ys[k + 1] + h11 * h[k] * m(k + 1);
}

// ------------------------------------------------------------------ geometry
function dims() {
  const v = $("#video");
  const W = v.videoWidth || S.meta.proxy.width, H = v.videoHeight || S.meta.proxy.height;
  const a = aspectNum(S.aspect);
  return { W, H, a, hMax: Math.min(H, W / a) };
}
function clampCrop(c) {          // crop inside frame, or frame inside crop when wider (padded)
  const { W, H } = dims();
  const lx = Math.min(c.w / 2, W - c.w / 2), hx = Math.max(c.w / 2, W - c.w / 2);
  const ly = Math.min(c.h / 2, H - c.h / 2), hy = Math.max(c.h / 2, H - c.h / 2);
  c.cx = Math.min(hx, Math.max(lx, c.cx)); c.cy = Math.min(hy, Math.max(ly, c.cy));
  return c;
}
function fromNorm(cxn, cyn, zoom) {   // keyframe units -> pixel crop
  const { W, H, a, hMax } = dims();
  const h = hMax / zoom;
  return clampCrop({ cx: cxn * W, cy: cyn * H, w: h * a, h, angle: 0 });
}
function toNorm(c) { const { W, H, hMax } = dims(); return { cx: c.cx / W, cy: c.cy / H, zoom: hMax / c.h }; }
function baseAt(t) {
  const kf = S.doc.keyframes, ts = kf.map((k) => k.t);
  const z = Math.exp(pchip(ts, kf.map((k) => Math.log(Math.max(k.zoom, 0.05))), t));
  return fromNorm(pchip(ts, kf.map((k) => k.cx), t), pchip(ts, kf.map((k) => k.cy), t), z);
}
function frameIdx(t) { return Math.max(0, Math.min(S.doc.n_frames - 1, Math.round(t * S.doc.fps))); }
function cropAt(t) {
  if (S.pending) return S.pending;
  const b = S.baked, { W, H } = dims();
  if (b && b.seq === S.bakeSeq) {
    const i = Math.min(frameIdx(t), b.cx.length - 1);
    return { cx: b.cx[i] * W, cy: b.cy[i] * H, w: b.w[i] * W, h: b.h[i] * H, angle: b.angle[i] };
  }
  return baseAt(t);
}

// ------------------------------------------------------------------ preview drawing
const pv = $("#preview"), pctx = pv.getContext("2d");
const canBlur = "filter" in pctx;
function sizePreview() {
  const wrap = $("#previewWrap"), a = aspectNum(S.aspect);
  const aw = wrap.clientWidth, ah = wrap.clientHeight;
  let w = aw, h = aw / a;
  if (h > ah) { h = ah; w = ah * a; }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  pv.style.width = w + "px"; pv.style.height = h + "px";
  pv.width = Math.round(w * dpr); pv.height = Math.round(h * dpr);
  draw();
}
function draw() {
  if (!S.doc) return;
  const v = $("#video"); if (!v.videoWidth) return;
  const c = cropAt(v.currentTime), { W, H } = dims();
  const ow = pv.width, oh = pv.height, s = c.h / oh;     // source px per canvas px
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  pctx.fillStyle = "#000"; pctx.fillRect(0, 0, ow, oh);
  const th = (c.angle * Math.PI) / 180;
  const ex = (c.w / 2) * Math.abs(Math.cos(th)) + (c.h / 2) * Math.abs(Math.sin(th));
  const ey = (c.w / 2) * Math.abs(Math.sin(th)) + (c.h / 2) * Math.abs(Math.cos(th));
  if (c.cx - ex < -0.5 || c.cx + ex > W + 0.5 || c.cy - ey < -0.5 || c.cy + ey > H + 0.5) {
    // crop reaches outside the source: blurred, darkened cover fill (same idea as the renderer)
    const k = Math.max(ow / W, oh / H) * 1.1;
    if (canBlur) pctx.filter = "blur(14px) brightness(0.55)";
    pctx.drawImage(v, (ow - W * k) / 2, (oh - H * k) / 2, W * k, H * k);
    pctx.filter = "none";
    if (!canBlur) { pctx.fillStyle = "rgba(0,0,0,.45)"; pctx.fillRect(0, 0, ow, oh); }
  }
  // output = R(-angle)/s * (src - C) + o/2   (inverse of vt/render.affine)
  pctx.setTransform(1, 0, 0, 1, ow / 2, oh / 2);
  pctx.rotate(-th);
  pctx.scale(1 / s, 1 / s);
  pctx.translate(-c.cx, -c.cy);
  pctx.drawImage(v, 0, 0, W, H);
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  $("#zoomVal").textContent = (dims().hMax / c.h).toFixed(2) + "×";
}

// ------------------------------------------------------------------ timeline
const tl = $("#tlScroll"), tlc = $("#tlCanvas"), tctx = tlc.getContext("2d");
function layoutTimeline() {
  const half = tl.clientWidth / 2, wpx = Math.ceil(S.doc.duration * PPS);
  $("#tlInner").style.width = wpx + 2 * half + "px";
  tlc.style.left = half + "px"; tlc.style.width = wpx + "px";
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  tlc.width = Math.min(Math.round(wpx * dpr), 32000); tlc.height = Math.round(tl.clientHeight * dpr);
  drawTimeline();
}
function drawTimeline() {
  if (!S.doc) return;
  const k = tlc.width / (S.doc.duration * PPS), H = tlc.height, ctx = tctx;
  const X = (t) => t * PPS * k, dpr = H / tl.clientHeight;
  ctx.clearRect(0, 0, tlc.width, H);
  ctx.fillStyle = "#15171c"; ctx.fillRect(0, 0, tlc.width, H);
  // ruler
  ctx.fillStyle = "#6b7280"; ctx.font = `${11 * dpr}px sans-serif`;
  for (let s = 0; s <= S.doc.duration; s++) {
    const x = X(s);
    ctx.fillRect(x, 0, 1 * dpr, (s % 5 === 0 ? 10 : 5) * dpr);
    if (s % 5 === 0) ctx.fillText(fmt(s).replace(".0", ""), x + 3 * dpr, 20 * dpr);
  }
  // beat markers: taller / brighter = stronger beat
  const by = 58 * dpr;
  for (const m of S.doc.markers) {
    const hgt = [6, 12, 20, 30][m.tier] * dpr;
    ctx.fillStyle = ["#3a3f4a", "#6b7280", "#c9a227", "#ffd166"][m.tier];
    ctx.fillRect(X(m.t) - 0.75 * dpr, by - hgt, 1.5 * dpr, hgt);
  }
  // effects
  for (const e of S.doc.effects) {
    const x = X(e.t), r = { light: 6, mid: 8, strong: 10 }[e.strength] * dpr;
    ctx.fillStyle = "#ff4d6d"; ctx.beginPath(); ctx.arc(x, by - 34 * dpr, r, 0, 7); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.font = `bold ${10 * dpr}px sans-serif`; ctx.textAlign = "center";
    ctx.fillText({ punch: "P", tilt: "T", both: "★" }[e.type], x, by - 30.5 * dpr); ctx.textAlign = "left";
  }
  // keyframes: filled = edited by you, outlined = automatic
  const ky = 76 * dpr, r = 6 * dpr;
  for (const kf of S.doc.keyframes) {
    const x = X(kf.t);
    ctx.beginPath(); ctx.moveTo(x, ky - r); ctx.lineTo(x + r, ky); ctx.lineTo(x, ky + r); ctx.lineTo(x - r, ky); ctx.closePath();
    if (kf.src === "user") { ctx.fillStyle = "#4dd0ff"; ctx.fill(); }
    else { ctx.strokeStyle = "#7c8594"; ctx.lineWidth = 1.5 * dpr; ctx.stroke(); }
  }
}
function curT() { return $("#video").currentTime; }
function scrollToT(t) { S.progScroll = true; tl.scrollLeft = t * PPS; requestAnimationFrame(() => (S.progScroll = false)); }
let seekRaf = 0;
tl.addEventListener("scroll", () => {
  if (S.progScroll || !S.doc) return;
  if (S.playing) pause();
  cancelAnimationFrame(seekRaf);
  seekRaf = requestAnimationFrame(() => {
    const t = Math.max(0, Math.min(S.doc.duration, tl.scrollLeft / PPS));
    $("#video").currentTime = t; updateTime(t);
  });
});
tlc.addEventListener("click", (ev) => {           // tap a keyframe / effect to jump to it
  const t = ev.offsetX / PPS;
  const near = [...S.doc.keyframes.map((k) => k.t), ...S.doc.effects.map((e) => e.t)]
    .filter((x) => Math.abs(x - t) < 12 / PPS).sort((a, b) => Math.abs(a - t) - Math.abs(b - t))[0];
  if (near !== undefined) seek(near);
});
function seek(t) { $("#video").currentTime = t; scrollToT(t); updateTime(t); }
function updateTime(t) { $("#time").textContent = fmt(t); }

// ------------------------------------------------------------------ playback
const video = $("#video");
function play() { video.play(); S.playing = true; $("#playBtn").textContent = "❚❚"; loop(); }
function pause() { video.pause(); S.playing = false; $("#playBtn").textContent = "▶"; }
$("#playBtn").onclick = () => (S.playing ? pause() : play());
function loop() {
  if (!S.playing) return;
  const t = curT(); scrollToT(t); updateTime(t); draw();
  if (video.ended) { pause(); return; }
  requestAnimationFrame(loop);
}
video.addEventListener("seeked", draw);
video.addEventListener("loadeddata", () => { sizePreview(); draw(); });
window.addEventListener("resize", () => { if (S.doc) { sizePreview(); layoutTimeline(); scrollToT(curT()); } });

// ------------------------------------------------------------------ bake + save
async function bakeNow() {
  const seq = ++S.bakeSeq;
  try {
    const b = await api(`/projects/${S.pid}/bake/${akey(S.aspect)}`, { method: "POST", body: JSON.stringify(S.doc) });
    if (seq === S.bakeSeq) { b.seq = seq; S.baked = b; draw(); }
  } catch (e) { if (e.message !== "login") toast("미리보기 계산 실패"); }
}
const bake = debounce(bakeNow, 200);
const save = debounce(async () => {
  try { await api(`/projects/${S.pid}/edit/${akey(S.aspect)}`, { method: "PUT", body: JSON.stringify(S.doc) }); S.dirty = false; }
  catch (e) { toast("저장 실패 - 네트워크 확인"); }
}, 800);
function changed() { S.dirty = true; S.bakeSeq++; drawTimeline(); draw(); bake(); save(); }

// ------------------------------------------------------------------ camera editing (drag / pinch)
function upsertKeyframe(t, c) {
  const n = toNorm(c), tol = 1.5 / S.doc.fps;
  const kf = { t: +t.toFixed(3), cx: +n.cx.toFixed(5), cy: +n.cy.toFixed(5), zoom: +n.zoom.toFixed(4), src: "user" };
  const i = S.doc.keyframes.findIndex((k) => Math.abs(k.t - t) <= tol);
  if (i >= 0) S.doc.keyframes[i] = kf; else S.doc.keyframes.push(kf);
  S.doc.keyframes.sort((a, b) => a.t - b.t);
}
const ptrs = new Map();
let gesture = null;
pv.addEventListener("pointerdown", (e) => {
  if (!S.doc) return;
  pv.setPointerCapture(e.pointerId);
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (S.playing) pause();
  if (!S.pending) S.pending = { ...baseAt(curT()) };       // edit the base camera, not the effects
  gesture = null;
  $("#editBadge").classList.remove("hidden");
});
pv.addEventListener("pointermove", (e) => {
  if (!ptrs.has(e.pointerId) || !S.pending) return;
  const prev = [...ptrs.values()];
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  const cur = [...ptrs.values()];
  const cssToSrc = S.pending.h / pv.clientHeight;
  const mid = (p) => ({ x: p.reduce((s, q) => s + q.x, 0) / p.length, y: p.reduce((s, q) => s + q.y, 0) / p.length });
  const m0 = mid(prev), m1 = mid(cur);
  if (cur.length >= 2) {
    const d0 = Math.hypot(prev[0].x - prev[1].x, prev[0].y - prev[1].y);
    const d1 = Math.hypot(cur[0].x - cur[1].x, cur[0].y - cur[1].y);
    if (d0 > 10) zoomPending(d1 / d0);
  }
  // dragging the picture moves the camera the other way (like moving a photo under a window)
  S.pending.cx -= (m1.x - m0.x) * cssToSrc;
  S.pending.cy -= (m1.y - m0.y) * cssToSrc;
  clampCrop(S.pending);
  draw();
});
function zoomPending(f) {
  const { a, hMax } = dims();
  const z = Math.min(6, Math.max(0.3, hMax / S.pending.h * f));
  S.pending.h = hMax / z; S.pending.w = S.pending.h * a;
  clampCrop(S.pending);
}
function endGesture(e) {
  ptrs.delete(e.pointerId);
  if (ptrs.size || !S.pending) return;
  upsertKeyframe(curT(), S.pending);
  S.pending = null;
  $("#editBadge").classList.add("hidden");
  changed();
}
pv.addEventListener("pointerup", endGesture);
pv.addEventListener("pointercancel", endGesture);
pv.addEventListener("wheel", (e) => {        // desktop: wheel = zoom
  e.preventDefault();
  if (!S.pending) S.pending = { ...baseAt(curT()) };
  zoomPending(e.deltaY < 0 ? 1.05 : 1 / 1.05); draw();
  clearTimeout(pv._wt); pv._wt = setTimeout(() => endGesture({ pointerId: -1 }), 350);
}, { passive: false });
function zoomStep(f) { S.pending = { ...baseAt(curT()) }; zoomPending(f); endGesture({ pointerId: -1 }); }
$("#zoomIn").onclick = () => zoomStep(1.1);
$("#zoomOut").onclick = () => zoomStep(1 / 1.1);
function nearestKf(t, tol = 0.15) {
  let best = -1, bd = tol;
  S.doc.keyframes.forEach((k, i) => { const d = Math.abs(k.t - t); if (d <= bd) { bd = d; best = i; } });
  return best;
}
$("#kfDel").onclick = () => {
  const i = nearestKf(curT());
  if (i < 0) return toast("플레이헤드에 키프레임이 없어요");
  if (S.doc.keyframes.length <= 1) return toast("마지막 키프레임은 지울 수 없어요");
  S.doc.keyframes.splice(i, 1); changed(); toast("키프레임 삭제");
};
$("#kfPrev").onclick = () => { const t = curT(); const k = S.doc.keyframes.filter((k) => k.t < t - 0.02).pop(); if (k) seek(k.t); };
$("#kfNext").onclick = () => { const t = curT(); const k = S.doc.keyframes.find((k) => k.t > t + 0.02); if (k) seek(k.t); };

// ------------------------------------------------------------------ effects
function segVal(id) { return $(`#${id} button.on`).dataset.v; }
$$(".seg").forEach((seg) => seg.addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b || seg.id === "aspectSeg") return;
  seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
}));
function nearestBeat(t, tol = 0.25) {
  let best = null, bd = tol;
  for (const m of S.doc.markers) { const d = Math.abs(m.t - t); if (d <= bd) { bd = d; best = m; } }
  return best;
}
function addEffect(t, beat) {
  const sv = segVal("fxStrength");
  const strength = sv === "auto" ? TIER_STRENGTH[beat ? beat.tier : 1] : sv;
  S.doc.effects = S.doc.effects.filter((e) => Math.abs(e.t - t) > 0.1);
  S.doc.effects.push({ t: +t.toFixed(3), type: segVal("fxType"), strength });
  S.doc.effects.sort((a, b) => a.t - b.t);
  return strength;
}
$("#fxAdd").onclick = () => {
  const beat = nearestBeat(curT()), t = beat ? beat.t : curT();
  const st = addEffect(t, beat); changed();
  toast(`${beat ? "비트에 맞춰 " : ""}효과 추가 (${STRENGTH_LABEL[st]})`);
};
$("#fxDel").onclick = () => {
  const t = curT(), n = S.doc.effects.length;
  S.doc.effects = S.doc.effects.filter((e) => Math.abs(e.t - t) > 0.25);
  if (S.doc.effects.length === n) return toast("여기엔 효과가 없어요");
  changed(); toast("효과 삭제");
};
$("#fxBulk").onclick = () => {
  const t = curT(), beats = S.doc.markers.filter((m) => m.tier >= 2 && Math.abs(m.t - t) <= 4);
  beats.forEach((m) => addEffect(m.t, m)); changed();
  toast(`센 비트 ${beats.length}개에 효과 추가`);
};

// ------------------------------------------------------------------ draft (regenerate)
function fillDraftPanel() {
  const d = S.doc.draft;
  $$("#presetSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === d.preset));
  $("#draftZoom").value = d.zoom; $("#draftZoomVal").textContent = (+d.zoom).toFixed(2) + "×";
  const box = $("#targets"); box.innerHTML = "";
  for (const id of S.meta.identities || []) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" value="${id.id}" ${d.targets.includes(id.id) ? "checked" : ""}> #${id.id}`;
    box.appendChild(l);
  }
  $("#idsImg").src = `${API}/projects/${S.pid}/file/ids.jpg`;
}
$("#draftZoom").oninput = (e) => ($("#draftZoomVal").textContent = (+e.target.value).toFixed(2) + "×");
$("#redraft").onclick = async () => {
  const edited = S.doc.keyframes.some((k) => k.src === "user");
  if (edited && !confirm("직접 고친 키프레임이 초기화돼요. 계속할까요?")) return;
  const targets = $$("#targets input:checked").map((i) => +i.value);
  if (!targets.length) return toast("따라갈 사람을 한 명 이상 골라주세요");
  $("#redraft").disabled = true; toast("초안 만드는 중…", 4000);
  try {
    S.doc = await api(`/projects/${S.pid}/draft/${akey(S.aspect)}`, {
      method: "POST",
      body: JSON.stringify({ preset: segVal("presetSeg"), zoom: +$("#draftZoom").value, targets, effects: S.doc.effects }),
    });
    changed(); toast("새 초안 적용");
  } catch (e) { toast("초안 생성 실패"); }
  $("#redraft").disabled = false;
};

// ------------------------------------------------------------------ tabs, aspect
$$("#tabs button").forEach((b) => (b.onclick = () => {
  $$("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  ["camera", "fx", "draft"].forEach((p) => $(`#panel-${p}`).classList.toggle("hidden", p !== b.dataset.tab));
  if (b.dataset.tab === "draft") fillDraftPanel();
}));
$$("#aspectSeg button").forEach((b) => (b.onclick = async () => {
  if (b.dataset.aspect === S.aspect) return;
  $$("#aspectSeg button").forEach((x) => x.classList.toggle("on", x === b));
  await loadAspect(b.dataset.aspect);
}));

// ------------------------------------------------------------------ export
$("#exportBtn").onclick = async () => {
  pause();
  const k = akey(S.aspect);
  $("#exportBox").classList.remove("hidden"); $("#exportLink").classList.add("hidden");
  $("#exportLabel").textContent = "렌더링 대기 중…"; $("#exportBar").style.width = "0";
  try {
    await api(`/projects/${S.pid}/edit/${k}`, { method: "PUT", body: JSON.stringify(S.doc) });
    await api(`/projects/${S.pid}/export/${k}`, { method: "POST", body: JSON.stringify(S.doc) });
  } catch (e) { $("#exportLabel").textContent = "시작 실패: " + e.message; return; }
  const poll = async () => {
    const m = await api(`/projects/${S.pid}`), st = m[`export_${k}`] || {};
    $("#exportBar").style.width = Math.round((st.progress || 0) * 100) + "%";
    if (st.status === "done") {
      $("#exportLabel").textContent = "완료!";
      const a = $("#exportLink"); a.href = `${API}/projects/${S.pid}/file/export_${k}.mp4?v=${st.finished}`;
      a.classList.remove("hidden");
    } else if (st.status === "error") {
      $("#exportLabel").textContent = "실패: " + (st.error || "");
    } else {
      $("#exportLabel").textContent = st.status === "queued" ? "다른 작업이 끝나길 기다리는 중…" : `렌더링 중… ${Math.round((st.progress || 0) * 100)}%`;
      setTimeout(poll, 1500);
    }
  };
  poll();
};
$("#exportClose").onclick = () => $("#exportBox").classList.add("hidden");

// ------------------------------------------------------------------ editor open
async function loadAspect(aspect) {
  if (S.doc && S.dirty) await api(`/projects/${S.pid}/edit/${akey(S.aspect)}`, { method: "PUT", body: JSON.stringify(S.doc) });
  S.aspect = aspect; S.baked = null; S.pending = null;
  S.doc = await api(`/projects/${S.pid}/edit/${akey(aspect)}`);
  $("#dur").textContent = fmt(S.doc.duration).replace(/\.\d$/, "");
  sizePreview(); layoutTimeline(); scrollToT(curT()); bakeNow();
  if (!$("#panel-draft").classList.contains("hidden")) fillDraftPanel();
}
async function openEditor(pid) {
  S.pid = pid; S.meta = await api(`/projects/${pid}`);
  show("editor");
  // H.264 everywhere that matters (iOS/Android); VP9 fallback for browsers without it
  const h264 = video.canPlayType('video/mp4; codecs="avc1.640028"') !== "";
  video.src = `${API}/projects/${pid}/file/proxy.${h264 ? "mp4" : "webm"}`;
  video.load();
  await new Promise((r) => (video.readyState >= 1 ? r() : video.addEventListener("loadedmetadata", r, { once: true })));
  // iOS Safari only decodes frames after the video has played once: prime it muted (allowed inline)
  try { video.muted = true; await video.play(); video.pause(); video.currentTime = 0; } catch (e) { /* ignore */ }
  video.muted = false;
  await loadAspect(S.aspect);
  history.replaceState(null, "", `#p=${pid}`);
}
$("#backBtn").onclick = async () => {
  pause();
  if (S.dirty) await api(`/projects/${S.pid}/edit/${akey(S.aspect)}`, { method: "PUT", body: JSON.stringify(S.doc) });
  S.doc = null; video.removeAttribute("src"); video.load();
  history.replaceState(null, "", "#"); openHome();
};

// ------------------------------------------------------------------ home / upload
const STATUS = { queued: "대기 중", proxy: "변환 중", analyzing: "분석 중", ready: "편집 가능", error: "오류" };
async function openHome() {
  show("home");
  const list = await api("/projects");
  const ul = $("#projects"); ul.innerHTML = "";
  for (const p of list) {
    const li = document.createElement("li");
    const pct = p.status === "ready" ? "" : ` ${Math.round((p.progress || 0) * 100)}%`;
    li.innerHTML = `<div><div class="name"></div><div class="st">${STATUS[p.status] || p.status}${pct}</div></div>`;
    li.querySelector(".name").textContent = p.name || p.id;
    const btn = document.createElement("button");
    btn.textContent = p.status === "ready" ? "편집" : "삭제";
    btn.className = p.status === "ready" ? "primary small" : "small";
    btn.onclick = async () => {
      if (p.status === "ready") return openEditor(p.id);
      if (confirm("삭제할까요?")) { await api(`/projects/${p.id}`, { method: "DELETE" }); openHome(); }
    };
    li.appendChild(btn); ul.appendChild(li);
  }
  clearTimeout(openHome._t);
  if (list.some((p) => !["ready", "error"].includes(p.status)) && !$("#home").classList.contains("hidden"))
    openHome._t = setTimeout(openHome, 2500);
}
$("#file").onchange = (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const xhr = new XMLHttpRequest();
  $("#uploadBox").classList.remove("hidden"); $("#uploadLabel").textContent = `업로드 중… ${f.name}`;
  xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) $("#uploadBar").style.width = (ev.loaded / ev.total) * 100 + "%"; };
  xhr.onload = () => {
    $("#uploadBox").classList.add("hidden"); e.target.value = "";
    if (xhr.status === 200) { toast("업로드 완료 - 분석을 시작해요", 2500); openHome(); }
    else if (xhr.status === 401) show("login"); else toast("업로드 실패");
  };
  xhr.onerror = () => { $("#uploadBox").classList.add("hidden"); toast("업로드 실패 - 네트워크 확인"); };
  xhr.open("POST", API + "/projects"); xhr.send(fd);
};

// ------------------------------------------------------------------ login + boot
$("#pwBtn").onclick = async () => {
  try {
    await fetch(API + "/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password: $("#pw").value }) })
      .then((r) => { if (!r.ok) throw new Error(); });
    boot();
  } catch { $("#pwErr").textContent = "비밀번호가 달라요"; }
};
$("#pw").addEventListener("keydown", (e) => e.key === "Enter" && $("#pwBtn").click());
window.addEventListener("beforeunload", (e) => { if (S.dirty) { e.preventDefault(); e.returnValue = ""; } });
async function boot() {
  const m = location.hash.match(/p=([\w-]+)/);
  try { if (m) await openEditor(m[1]); else await openHome(); }
  catch (e) { if (e.message !== "login") { console.error(e); openHome(); } }
}
window.addEventListener("hashchange", () => {
  const m = location.hash.match(/p=([\w-]+)/);
  if (m && m[1] !== S.pid) openEditor(m[1]);
});
boot();
