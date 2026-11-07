// Clothing-colour descriptor (port of vt/appearance.py): sqrt-normalised HSV histograms of
// head / torso / legs, weighted so dot(a, b) is a weighted Bhattacharyya coefficient.
// Computed on the letterboxed model input image (RGBA, size x size) to avoid another canvas.

const HB = 12, SB = 4, VB = 4, NB = HB * SB * VB;
export const REGIONS = [["head", 0.2], ["torso", 0.45], ["legs", 0.35]];
export const DIM = NB * REGIONS.length;
const SHOULDERS = [5, 6], HIPS = [11, 12], KNEES = [13, 14], ANKLES = [15, 16];

function pts(k, idx, thr = 0.4) {
  const out = idx.filter((i) => k[3 * i + 2] > thr).map((i) => [k[3 * i], k[3 * i + 1]]);
  return out.length ? out : null;
}

export function regions(box, k) {
  const [x1, y1, x2, y2] = box, w = x2 - x1, h = y2 - y1, cx = (x1 + x2) / 2;
  const sh = pts(k, SHOULDERS), hp = pts(k, HIPS);
  const lo = pts(k, ANKLES) || pts(k, KNEES);
  if (sh && hp) {
    const ys = sh.reduce((s, p) => s + p[1], 0) / sh.length, yh = hp.reduce((s, p) => s + p[1], 0) / hp.length;
    const xs = [...sh, ...hp].map((p) => p[0]);
    const tx1 = Math.min(...xs), tx2 = Math.max(...xs), pad = 0.15 * (tx2 - tx1);
    const ly2 = lo ? Math.max(...lo.map((p) => p[1])) : y2;
    return { head: [cx - 0.2 * w, y1, cx + 0.2 * w, ys], torso: [tx1 + pad, ys, tx2 - pad, yh], legs: [tx1, yh, tx2, ly2] };
  }
  return {
    head: [cx - 0.2 * w, y1, cx + 0.2 * w, y1 + 0.15 * h],
    torso: [cx - 0.25 * w, y1 + 0.2 * h, cx + 0.25 * w, y1 + 0.5 * h],
    legs: [cx - 0.25 * w, y1 + 0.55 * h, cx + 0.25 * w, y1 + 0.95 * h],
  };
}

function hsvBin(r, g, b) {             // OpenCV 8-bit HSV conventions (H 0..180)
  const v = Math.max(r, g, b), mn = Math.min(r, g, b), d = v - mn;
  const s = v ? Math.round((d / v) * 255) : 0;
  let hh = 0;
  if (d) {
    if (v === r) hh = (60 * (g - b)) / d; else if (v === g) hh = 120 + (60 * (b - r)) / d; else hh = 240 + (60 * (r - g)) / d;
    if (hh < 0) hh += 360;
  }
  const H = Math.min(179, Math.round(hh / 2));
  return Math.floor((H * HB) / 180) * SB * VB + Math.floor((s * SB) / 256) * VB + Math.floor((v * VB) / 256);
}

/**
 * rgba: Uint8ClampedArray of the letterboxed image (size x size); box/kpts in SOURCE pixels;
 * lb: letterbox geometry {r, left, top, size}.
 */
export function describe(rgba, lb, box, kpts) {
  const out = new Float32Array(DIM), S = lb.size;
  const reg = regions(box, kpts);
  REGIONS.forEach(([name, wgt], ri) => {
    const [a, b, c, d] = reg[name];
    // source -> letterbox pixels; int() truncation like the Python version
    let rx1 = Math.trunc(Math.max(0, Math.min(a, c) * lb.r + lb.left)), rx2 = Math.trunc(Math.min(lb.left + lb.nw, Math.max(a, c) * lb.r + lb.left));
    let ry1 = Math.trunc(Math.max(0, Math.min(b, d) * lb.r + lb.top)), ry2 = Math.trunc(Math.min(lb.top + lb.nh, Math.max(b, d) * lb.r + lb.top));
    rx1 = Math.max(rx1, lb.left); ry1 = Math.max(ry1, lb.top);
    if (rx2 - rx1 < 2 || ry2 - ry1 < 2) return;
    const hist = new Float64Array(NB);
    let n = 0;
    for (let y = ry1; y < ry2; y++) for (let x = rx1; x < rx2; x++) {
      const p = (y * S + x) * 4;
      hist[hsvBin(rgba[p], rgba[p + 1], rgba[p + 2])]++; n++;
    }
    const sw = Math.sqrt(wgt);
    for (let i = 0; i < NB; i++) out[ri * NB + i] = sw * Math.sqrt(hist[i] / n);
  });
  return out;
}

export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

/** mean of descriptors, each region re-normalised so self-similarity stays 1 */
export function normalizeMean(feats) {
  const m = new Float64Array(DIM);
  for (const f of feats) for (let i = 0; i < DIM; i++) m[i] += f[i];
  for (let i = 0; i < DIM; i++) m[i] /= Math.max(feats.length, 1);
  REGIONS.forEach(([, w], ri) => {
    let s = 0; for (let i = ri * NB; i < (ri + 1) * NB; i++) s += m[i] * m[i];
    const norm = Math.sqrt(s);
    if (norm > 0) for (let i = ri * NB; i < (ri + 1) * NB; i++) m[i] = (m[i] / norm) * Math.sqrt(w);
  });
  return m;
}

/** weighted mean like normalize_mean(np.stack([feat * weight, ...])) */
export function weightedMean(feats, weights) {
  return normalizeMean(feats.map((f, i) => f.map((v) => v * weights[i])));
}

/** per box: largest fraction of its area covered by any other box */
export function overlapRatio(boxes) {
  return boxes.map((a, i) => {
    let best = 0;
    const area = Math.max((a[2] - a[0]) * (a[3] - a[1]), 1e-6);
    boxes.forEach((b, j) => {
      if (i === j) return;
      const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
      const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      best = Math.max(best, (ix * iy) / area);
    });
    return best;
  });
}
