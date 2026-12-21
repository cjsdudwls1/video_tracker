// Beat effects on top of a camera plan (port of vt/effects.py apply, vt/camera._max_tilt /
// _tilt_fit_scale, and vt/signals.motion_energy for ranking beats). Pure JS, no DOM.
//
// Effect = {t: seconds, type: "punch" | "both", strength: "light" | "mid" | "strong"}
// The plan is per frame in source display pixels: {cx, cy, w, h, subject?: [x1[], y1[], x2[], y2[]]}.

import { interp, interpNan, percentile } from "./util.js";

// On-device strengths (a pro editor punched up to ~130 % zoom): crop shrink fraction, tilt degrees.
// The server keeps its own, gentler table (vt/effects.py STRENGTH: 0.08 / 0.13 / 0.18).
export const STRENGTH = {
  light: { punch: 0.10, tilt: 2.0 },
  mid: { punch: 0.18, tilt: 3.5 },
  strong: { punch: 0.25, tilt: 5.0 },
};
export const TIER_STRENGTH = { 3: "strong", 2: "mid", 1: "light", 0: "light" };
export const ATTACK = 0.07;        // s, ramp-in that peaks exactly on the beat
export const PUNCH_DECAY = 0.24;   // s
export const TILT_DECAY = 0.53;    // s
export const TILT_MAX_ZOOM = 0.8;  // zoom in at most 20 % to make room for a tilt
export const SNAP = 0.15;          // s, snap a chosen time to a beat this close

export function pulse(t, t0, decay) {
  if (t < t0) { let r = (t - (t0 - ATTACK)) / ATTACK; r = Math.min(Math.max(r, 0), 1); return r * r * (3 - 2 * r); }
  return Math.exp(-(t - t0) / decay);
}

/** nearest beat time within tol, else t itself: {t, beat|null} */
export function snap(t, beatTimes, tol = SNAP) {
  let best = null, bd = Infinity;
  for (const b of beatTimes) { const d = Math.abs(b - t); if (d < bd) { bd = d; best = b; } }
  return best !== null && bd <= tol ? { t: best, snapped: true } : { t, snapped: false };
}

/** scale (<= 1) of the crop about its centre so the crop rotated by deg stays in the frame */
export function tiltFitScale(cx, cy, w, h, W, H, deg) {
  const th = (Math.abs(deg) * Math.PI) / 180;
  const ex = (w / 2) * Math.cos(th) + (h / 2) * Math.sin(th), ey = (w / 2) * Math.sin(th) + (h / 2) * Math.cos(th);
  const kx = Math.min(cx, W - cx) / Math.max(ex, 1e-6), ky = Math.min(cy, H - cy) / Math.max(ey, 1e-6);
  return Math.min(Math.max(Math.min(kx, ky), 0), 1);
}

/** largest |angle| <= |want| (deg) keeping the rotated crop inside the frame */
export function maxTilt(cx, cy, w, h, W, H, want) {
  let lo = 0, hi = Math.abs(want);
  for (let it = 0; it < 12; it++) {
    const mid = (lo + hi) / 2, th = (mid * Math.PI) / 180;
    const ex = (w / 2) * Math.cos(th) + (h / 2) * Math.sin(th), ey = (w / 2) * Math.sin(th) + (h / 2) * Math.cos(th);
    if (cx - ex >= -0.5 && cx + ex <= W + 0.5 && cy - ey >= -0.5 && cy + ey <= H + 0.5) lo = mid; else hi = mid;
  }
  return Math.sign(want) * lo;
}

/**
 * Bake effects into a copy of `plan` (per-frame arrays, frame i at time i / fps).
 * protectBody: never punch so far that the subject leaves the shrunk crop.
 * aim (on-device addition): the shrunk crop may sit anywhere inside the original crop, so it moves
 * toward the subject's centre (the "nudge to keep them centred" an editor does by hand); it scales
 * with the punch, so it eases in and out with it.
 */
export function applyEffects(plan, effects, { fps, W, H, protectBody = true, aim = true, table = STRENGTH } = {}) {
  const n = plan.cx.length;
  const punch = new Float64Array(n), tilt = new Float64Array(n);
  let sign = 1;
  const baked = [];
  for (const e of [...effects].sort((a, b) => a.t - b.t)) {
    const s = table[e.strength] || table.mid, kind = e.type || "punch";
    const i0 = Math.max(0, Math.floor((e.t - ATTACK) * fps)), iP = Math.min(n - 1, Math.ceil((e.t + 8 * PUNCH_DECAY) * fps));
    if (kind === "punch" || kind === "both") for (let i = i0; i <= iP; i++) punch[i] = Math.max(punch[i], s.punch * pulse(i / fps, e.t, PUNCH_DECAY));
    if (kind === "tilt" || kind === "both") {
      const iT = Math.min(n - 1, Math.ceil((e.t + 8 * TILT_DECAY) * fps));
      for (let i = i0; i <= iT; i++) { const sh = s.tilt * sign * pulse(i / fps, e.t, TILT_DECAY); if (Math.abs(sh) > Math.abs(tilt[i])) tilt[i] = sh; }
      sign = -sign;
    }
    baked.push({ t: +e.t.toFixed(3), type: kind, strength: e.strength });
  }
  const cx = Float64Array.from(plan.cx), cy = Float64Array.from(plan.cy), w = Float64Array.from(plan.w), h = Float64Array.from(plan.h);
  const angle = plan.angle ? Float64Array.from(plan.angle) : new Float64Array(n);
  const sb = plan.subject;
  for (let i = 0; i < n; i++) {
    if (punch[i] === 0 && tilt[i] === 0) continue;
    let k = 1 - punch[i];
    if (sb && punch[i] > 0) {
      const x1 = sb[0][i], y1 = sb[1][i], x2 = sb[2][i], y2 = sb[3][i];
      const place = (kk) => {           // centre of the shrunk crop, kept inside the original crop
        if (!aim) return [plan.cx[i], plan.cy[i]];
        const mx = (plan.w[i] * (1 - kk)) / 2, my = (plan.h[i] * (1 - kk)) / 2;
        const clamp = (v, c, m) => Math.min(Math.max(v, c - m), c + m);
        return [clamp((x1 + x2) / 2, plan.cx[i], mx), clamp((y1 + y2) / 2, plan.cy[i], my)];
      };
      if (protectBody) {
        const [px, py] = place(k);
        const need = Math.max((2 * Math.max(px - x1, x2 - px)) / plan.w[i], (2 * Math.max(py - y1, y2 - py)) / plan.h[i]) * 1.03;
        k = Math.max(k, Math.min(need, 1));
      }
      [cx[i], cy[i]] = place(k);
    }
    w[i] *= k; h[i] *= k;
    if (tilt[i] !== 0) {
      const padded = w[i] > W + 1 || h[i] > H + 1;
      if (!padded) {
        const kt = Math.max(tiltFitScale(cx[i], cy[i], w[i], h[i], W, H, tilt[i]), TILT_MAX_ZOOM);
        w[i] *= kt; h[i] *= kt;
        tilt[i] = maxTilt(cx[i], cy[i], w[i], h[i], W, H, tilt[i]);
      }
      angle[i] += tilt[i];
    }
  }
  return { ...plan, cx, cy, w, h, angle, effects: baked };
}

/**
 * Dancers' motion energy per sampled frame (vt/signals.motion_energy): mean keypoint speed of the
 * targets in body heights per second, normalised like vt/camera.plan (/ 90th percentile, <= 1.5).
 * Returns a function time -> energy, or null when there is no usable motion.
 */
export function danceEnergy(dets, ident, targets, sampleFrames, fps, kpConf = 0.3) {
  const S = sampleFrames.length, ts = sampleFrames.map((f) => f / fps);
  const pos = new Map(sampleFrames.map((f, i) => [f, i]));
  const acc = Array.from({ length: S }, () => []);
  for (const iid of targets) {
    const rows = []; dets.forEach((d, r) => { if (ident[r] === iid) rows.push(r); });
    rows.sort((a, b) => dets[a].frame - dets[b].frame);
    for (let j = 0; j + 1 < rows.length; j++) {
      const d0 = dets[rows[j]], d1 = dets[rows[j + 1]], s0 = pos.get(d0.frame), s1 = pos.get(d1.frame);
      if (s1 - s0 !== 1) continue;
      const k0 = d0.kpts, k1 = d1.kpts, h = Math.max(d1.box[3] - d1.box[1], 1), dt = ts[s1] - ts[s0];
      let sum = 0, cnt = 0;
      for (let k = 0; k < 17; k++) {
        if (k0[3 * k + 2] > kpConf && k1[3 * k + 2] > kpConf) { sum += Math.hypot(k1[3 * k] - k0[3 * k], k1[3 * k + 1] - k0[3 * k + 1]) / h / dt; cnt++; }
      }
      if (cnt >= 4) acc[s1].push(sum / cnt);
    }
  }
  const e = acc.map((a) => (a.length ? a.reduce((p, v) => p + v, 0) / a.length : NaN));
  if (!e.some((v) => !Number.isNaN(v))) return null;
  const filled = interpNan(ts, e), p90 = percentile(filled, 90) + 1e-6;
  const en = filled.map((v) => Math.min(Math.max(v / p90, 0), 1.5));
  return (t) => interp([t], ts, en)[0];
}
