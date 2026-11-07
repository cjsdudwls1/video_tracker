// Small numeric helpers mirroring the scipy.ndimage / numpy calls used by the Python pipeline.
// Pure functions on plain arrays / Float64Array, usable in the browser and in Node (tests).

export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

// scipy 'reflect' boundary (d c b a | a b c d | d c b a)
function reflectIndex(i, n) {
  if (n === 1) return 0;
  const p = 2 * n;
  i = ((i % p) + p) % p;
  return i < n ? i : p - 1 - i;
}

/** scipy.ndimage.gaussian_filter1d(x, sigma) with mode='reflect', truncate=4 */
export function gaussian1d(x, sigma) {
  const n = x.length, out = new Float64Array(n);
  if (!(sigma > 0)) { out.set(x); return out; }
  const r = Math.round(4 * sigma), k = new Float64Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-0.5 * (i / sigma) ** 2); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let j = -r; j <= r; j++) acc += k[j + r] * x[reflectIndex(i + j, n)];
    out[i] = acc;
  }
  return out;
}

/** scipy.ndimage.maximum_filter1d / minimum_filter1d, centred window, mode='reflect' */
function rankFilter(x, size, cmp) {
  const n = x.length, out = new Float64Array(n), h = Math.floor(size / 2);
  for (let i = 0; i < n; i++) {
    let v = x[reflectIndex(i - h, n)];
    for (let j = i - h + 1; j < i - h + size; j++) { const y = x[reflectIndex(j, n)]; if (cmp(y, v)) v = y; }
    out[i] = v;
  }
  return out;
}
export const maxFilter1d = (x, size) => rankFilter(x, size, (a, b) => a > b);
export const minFilter1d = (x, size) => rankFilter(x, size, (a, b) => a < b);

/** median filter of odd size, mode='nearest' */
export function medianFilter(x, size) {
  const n = x.length, h = Math.floor(size / 2), out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const w = [];
    for (let j = i - h; j <= i + h; j++) w.push(x[clamp(j, 0, n - 1)]);
    w.sort((a, b) => a - b);
    out[i] = w[h];
  }
  return out;
}

/** numpy.interp (xp increasing), edge values held */
export function interp(xq, xp, fp) {
  const out = new Float64Array(xq.length), n = xp.length;
  let k = 0;
  for (let i = 0; i < xq.length; i++) {
    const x = xq[i];
    if (x <= xp[0]) { out[i] = fp[0]; continue; }
    if (x >= xp[n - 1]) { out[i] = fp[n - 1]; continue; }
    while (k < n - 2 && xp[k + 1] < x) k++;
    while (k > 0 && xp[k] > x) k--;
    const t = (x - xp[k]) / (xp[k + 1] - xp[k]);
    out[i] = fp[k] + t * (fp[k + 1] - fp[k]);
  }
  return out;
}

/** linear interpolation over NaNs, edges held (vt.signals._interp_nan) */
export function interpNan(t, y) {
  const xp = [], fp = [];
  for (let i = 0; i < y.length; i++) if (!Number.isNaN(y[i])) { xp.push(t[i]); fp.push(y[i]); }
  if (!xp.length) return Float64Array.from(y);
  return interp(t, xp, fp);
}

export function median(a) {
  const s = Array.from(a).sort((x, y) => x - y), n = s.length;
  if (!n) return NaN;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** numpy.percentile with linear interpolation */
export function percentile(a, q) {
  const s = Array.from(a).sort((x, y) => x - y), n = s.length;
  if (!n) return NaN;
  const pos = (q / 100) * (n - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function boxIou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = ix * iy;
  return i / Math.max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6);
}

/** Hungarian algorithm (minimise). cost: array of rows (n x m). Returns [[row, col], ...]. */
export function linearSumAssignment(cost) {
  const n = cost.length, m = n ? cost[0].length : 0;
  if (!n || !m) return [];
  const transpose = n > m;
  const C = transpose ? Array.from({ length: m }, (_, j) => cost.map((r) => r[j])) : cost;
  const R = C.length, K = C[0].length;           // R <= K
  const INF = 1e18, u = new Float64Array(R + 1), v = new Float64Array(K + 1);
  const p = new Int32Array(K + 1), way = new Int32Array(K + 1);
  for (let i = 1; i <= R; i++) {
    p[0] = i; let j0 = 0;
    const minv = new Float64Array(K + 1).fill(INF), used = new Uint8Array(K + 1);
    do {
      used[j0] = 1; const i0 = p[j0]; let delta = INF, j1 = 0;
      for (let j = 1; j <= K; j++) if (!used[j]) {
        const cur = C[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= K; j++) if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = [];
  for (let j = 1; j <= K; j++) if (p[j]) out.push(transpose ? [j - 1, p[j] - 1] : [p[j] - 1, j - 1]);
  return out;
}
