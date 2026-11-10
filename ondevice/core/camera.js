// Virtual camera for the automatic drafts (port of vt/signals.py target_boxes / travel_speed and
// the zoom-locked branch of vt/camera.plan + vt/smoothing.l1_path). No beat effects here: drafts
// only follow + zoom; effects are added by the user later.

import { gaussian1d, interp, interpNan, maxFilter1d, median, medianFilter } from "./util.js";

export const DRAFTS = {
  //       margin, travel zoom, zoom smoothing (s), L1 path stiffness, zoom band
  low: { base: 1.3, travel: 0.1, sizeSigma: 2.0, stiffness: 6.0, band: 0.0 },
  mid: { base: 1.3, travel: 0.3, sizeSigma: 0.8, stiffness: 1.0, band: 0.05 },
  high: { base: 1.3, travel: 0.55, sizeSigma: 0.35, stiffness: 0.35, band: 0.10 },
};
const DEFAULT_OUT_H = { "9:16": 1920, "4:5": 1350, "1:1": 1080, "4:3": 1080, "16:9": 1080 };
const AUTO_ZOOM_MARGIN = 1.3;
// On-device framing choice: room around the dancers (1.3 = server default). wide = no zoom at all.
export const FRAMING = { close: 1.3, normal: 1.7, wide: null };

export const aspectNum = (a) => { const [x, y] = a.split(":").map(Number); return x / y; };

export function outputSize(aspect, W, H) {
  const a = aspectNum(aspect), hMax = Math.min(H, W / a);
  // any other "w:h" (the source's own ratio): long side 1920
  const oh = Math.floor(Math.min(DEFAULT_OUT_H[aspect] || (a < 1 ? 1920 : Math.round(1920 / a)), hMax) / 2) * 2;
  return [Math.round((oh * a) / 2) * 2, oh];
}

/** Union box of the target identities per sampled frame (NaN where nobody is visible). */
export function targetBoxes(dets, ident, targets, sampleFrames, fps, holdS = 1.5) {
  const S = sampleFrames.length, ts = sampleFrames.map((f) => f / fps);
  const pos = new Map(sampleFrames.map((f, i) => [f, i]));
  const per = new Map();
  for (const iid of targets) {
    const b = Array.from({ length: 4 }, () => new Float64Array(S).fill(NaN));
    dets.forEach((d, r) => { if (ident[r] === iid) { const s = pos.get(d.frame); for (let k = 0; k < 4; k++) b[k][s] = d.box[k]; } });
    const seen = Array.from(b[0], (v) => !Number.isNaN(v));
    if (!seen.some(Boolean)) { per.set(iid, b); continue; }
    const filled = b.map((col) => interpNan(ts, col));
    const keep = seen.slice(), idx = seen.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    for (let j = 0; j + 1 < idx.length; j++) {
      const a = idx[j], c = idx[j + 1];
      if (c - a > 1 && ts[c] - ts[a] <= holdS) for (let i = a + 1; i < c; i++) keep[i] = true;
    }
    for (let k = 0; k < 4; k++) for (let i = 0; i < S; i++) if (!keep[i]) filled[k][i] = NaN;
    for (let k = 0; k < 4; k++) {                    // 3-tap median over the visible samples
      const vi = []; for (let i = 0; i < S; i++) if (!Number.isNaN(filled[k][i])) vi.push(i);
      if (vi.length >= 3) { const m = medianFilter(vi.map((i) => filled[k][i]), 3); vi.forEach((i, j) => (filled[k][i] = m[j])); }
    }
    per.set(iid, filled);
  }
  const union = Array.from({ length: 4 }, () => new Float64Array(S).fill(NaN));
  for (let s = 0; s < S; s++) {
    let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity, any = false;
    for (const iid of targets) {
      const b = per.get(iid); if (!b || Number.isNaN(b[0][s])) continue;
      any = true; x1 = Math.min(x1, b[0][s]); y1 = Math.min(y1, b[1][s]); x2 = Math.max(x2, b[2][s]); y2 = Math.max(y2, b[3][s]);
    }
    if (any) { union[0][s] = x1; union[1][s] = y1; union[2][s] = x2; union[3][s] = y2; }
  }
  return union;                                   // [x1[], y1[], x2[], y2[]]
}

function gradient(y) {
  const n = y.length, g = new Float64Array(n);
  if (n < 2) return g;
  g[0] = y[1] - y[0]; g[n - 1] = y[n - 1] - y[n - 2];
  for (let i = 1; i < n - 1; i++) g[i] = (y[i + 1] - y[i - 1]) / 2;
  return g;
}

/** framing-centre speed in subject heights per second (+ half the width change) */
export function travelSpeed(union, ts) {
  const cx = interpNan(ts, union[0].map((v, i) => (v + union[2][i]) / 2));
  const cy = interpNan(ts, union[1].map((v, i) => (v + union[3][i]) / 2));
  const h = interpNan(ts, union[3].map((v, i) => v - union[1][i]));
  const w = interpNan(ts, union[2].map((v, i) => v - union[0][i]));
  const dt = gradient(ts), gx = gradient(cx), gy = gradient(cy), gw = gradient(w);
  const v = cx.map((_, i) => (Math.hypot(gx[i], gy[i]) / Math.max(h[i], 1) + (0.5 * Math.abs(gw[i])) / Math.max(h[i], 1)) / dt[i]);
  return gaussian1d(v, Math.max(1, 0.4 / median(dt)));
}

export function autoZoom(union, aspect, W, H, margin = AUTO_ZOOM_MARGIN) {
  const a = aspectNum(aspect), v = [];
  for (let s = 0; s < union[0].length; s++) if (!Number.isNaN(union[0][s])) v.push(Math.max(union[3][s] - union[1][s], (union[2][s] - union[0][s]) / a));
  if (!v.length) return 1.0;
  if (!margin) return 1.0;
  return Math.max(1.0, Math.round((Math.min(H, W / a) / (median(v) * margin)) * 100) / 100);
}

/**
 * L1-optimal path (vt/smoothing.l1_path): min integral(w_c|p-x| + w1|p'| + w2|p''| + w3|p'''|)
 * s.t. lo <= p <= hi. highs: a loaded highs-js instance.
 */
export function l1Path(highs, x, fps, lo, hi, { wc = 1.0, w1 = 0.25, w2 = 0.04, w3 = 0.004 } = {}) {
  const n = x.length, dt = 1 / fps;
  const stencils = [[[1], wc], [[-1, 1], w1], [[1, -2, 1], w2], [[-1, 3, -3, 1], w3]];
  const sizes = stencils.map(([s]) => n - s.length + 1);
  const nv = n + sizes.reduce((a, b) => a + b, 0);
  const colCost = new Float64Array(nv), colLower = new Float64Array(nv), colUpper = new Float64Array(nv);
  for (let i = 0; i < n; i++) { colLower[i] = Math.min(lo[i], hi[i]); colUpper[i] = Math.max(lo[i], hi[i]); }
  const starts = [0], indices = [], values = [], rowLower = [], rowUpper = [];
  let off = n;
  stencils.forEach(([st, w], b) => {
    const m = sizes[b], scale = 1 / dt ** (st.length - 1);
    for (let i = 0; i < m; i++) { colCost[off + i] = w * dt; colLower[off + i] = 0; colUpper[off + i] = highs.infinity; }
    for (const sign of [1, -1]) for (let i = 0; i < m; i++) {
      st.forEach((c, j) => { indices.push(i + j); values.push(sign * c * scale); });
      indices.push(off + i); values.push(-1);
      starts.push(indices.length);
      rowLower.push(-highs.infinity); rowUpper.push(b === 0 ? sign * x[i] : 0);
    }
    off += m;
  });
  const model = highs.createModel({
    numCols: nv, numRows: rowUpper.length, colCost, colLower, colUpper,
    rowLower: Float64Array.from(rowLower), rowUpper: Float64Array.from(rowUpper),
    matrix: { format: "csr", numRows: rowUpper.length, numCols: nv, starts: Int32Array.from(starts), indices: Int32Array.from(indices), values: Float64Array.from(values) },
  });
  try {
    model.options.set({ output_flag: false });
    model.run();
    return Float64Array.from(model.getSolution().colValue.subarray(0, n));
  } finally { model.dispose(); }
}

/**
 * One automatic draft (low / mid / high) for one aspect, zoom-locked around `zoom`.
 * Returns per-frame {cx, cy, w, h} in source display pixels + metadata.
 */
export function planDraft({ union, travel, sampleFrames, fps, nFrames, W, H, aspect, draft, zoom, highs, tune = null }) {
  const p = { ...DRAFTS[draft], ...(tune || {}) }, a = aspectNum(aspect), n = nFrames;
  const t = Float64Array.from({ length: n }, (_, i) => i / fps), st = sampleFrames.map((f) => f / fps);
  const ok = []; for (let s = 0; s < st.length; s++) if (!Number.isNaN(union[0][s])) ok.push(s);
  const box = ok.length ? union.map((col) => interp(t, ok.map((s) => st[s]), ok.map((s) => col[s])))
    : [new Float64Array(n), new Float64Array(n), new Float64Array(n).fill(W), new Float64Array(n).fill(H)];
  const win = (s) => Math.max(1, Math.floor(s * fps)) | 1;
  const bw = box[2].map((v, i) => v - box[0][i]), bh = box[3].map((v, i) => v - box[1][i]);

  const hBase0 = bh.map((v, i) => Math.max(v * p.base, (bw[i] * p.base) / a));
  const hBase = gaussian1d(maxFilter1d(hBase0, win(1.0)), p.sizeSigma * fps);
  const tr = interp(t, st, travel);
  const hDyn = hBase.map((v, i) => v * (1 + p.travel * Math.min(Math.max(tr[i], 0), 1.5)));
  const hMax = Math.min(H, W / a);
  zoom = zoom || autoZoom(union, aspect, W, H);
  const base = hMax / zoom, med = median(hDyn);
  let h = hDyn.map((v) => base * Math.min(Math.max(v / med, 1 - p.band), 1 + p.band));
  if (p.band > 0) h = gaussian1d(h, 0.1 * fps);
  h = h.map((v) => Math.min(v, hMax));             // never ask for a crop larger than the frame
  const w = h.map((v) => v * a);

  const flo = (sz, F) => sz.map((v) => Math.min(v / 2, F - v / 2)), fhi = (sz, F) => sz.map((v) => Math.max(v / 2, F - v / 2));
  const floX = flo(w, W), fhiX = fhi(w, W), floY = flo(h, H), fhiY = fhi(h, H);
  const cb = box.map((col) => gaussian1d(col, 0.2 * fps));
  const cl = (v, i, lo, hi) => Math.min(Math.max(v, lo[i]), hi[i]);
  const loX = cb[2].map((v, i) => cl(v + 0.025 * w[i] - w[i] / 2, i, floX, fhiX));
  const hiX = cb[0].map((v, i) => cl(v - 0.025 * w[i] + w[i] / 2, i, floX, fhiX));
  const loY = cb[3].map((v, i) => cl(v + 0.015 * h[i] - h[i] / 2, i, floY, fhiY));
  const hiY = cb[1].map((v, i) => cl(v - 0.015 * h[i] + h[i] / 2, i, floY, fhiY));
  const tx = box[0].map((v, i) => (v + box[2][i]) / 2), ty = box[1].map((v, i) => (v + box[3][i]) / 2);
  for (let i = 0; i < n; i++) {
    if (loX[i] > hiX[i]) { loX[i] = floX[i]; hiX[i] = fhiX[i]; }
    if (loY[i] > hiY[i]) { ty[i] = box[1][i] - 0.04 * h[i] + h[i] / 2; loY[i] = floY[i]; hiY[i] = fhiY[i]; }
  }
  const kw = { w1: 0.25 * p.stiffness, w2: 0.04 * p.stiffness, w3: 0.004 * p.stiffness };
  const nz = (arr) => arr.map((v) => v / H);
  let cx = l1Path(highs, nz(tx), fps, nz(loX), nz(hiX), kw).map((v) => v * H);
  let cy = l1Path(highs, nz(ty), fps, nz(loY), nz(hiY), kw).map((v) => v * H);
  cx = cx.map((v, i) => cl(v, i, floX, fhiX)); cy = cy.map((v, i) => cl(v, i, floY, fhiY));
  return { cx, cy, w, h, zoom, hMax, subject: box };
}
