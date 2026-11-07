// ByteTrack (the association core of the BoT-SORT config used on the server: static camera,
// no GMC, no ReID). Thresholds mirror configs/botsort_static.yaml.

import { linearSumAssignment } from "./util.js";

const CFG = { high: 0.3, low: 0.1, newTrack: 0.4, buffer: 30, match: 0.8 };
const WP = 1 / 20, WV = 1 / 160;      // Kalman std weights (position, velocity)

// ---- tiny dense linear algebra for the 8-dim constant-velocity Kalman filter (x, y, a, h + v)
const mat = (r, c, f = 0) => Array.from({ length: r }, () => new Array(c).fill(f));
function mul(A, B) {
  const r = A.length, k = B.length, c = B[0].length, O = mat(r, c);
  for (let i = 0; i < r; i++) for (let p = 0; p < k; p++) { const a = A[i][p]; if (a) for (let j = 0; j < c; j++) O[i][j] += a * B[p][j]; }
  return O;
}
const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
function inv4(M) {                       // Gauss-Jordan, 4x4 SPD
  const n = 4, A = M.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    const d = A[c][c]; for (let j = 0; j < 2 * n; j++) A[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c]; if (f) for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[c][j]; }
  }
  return A.map((r) => r.slice(n));
}
const F = (() => { const m = mat(8, 8); for (let i = 0; i < 8; i++) m[i][i] = 1; for (let i = 0; i < 4; i++) m[i][i + 4] = 1; return m; })();
const Hm = (() => { const m = mat(4, 8); for (let i = 0; i < 4; i++) m[i][i] = 1; return m; })();
const diag = (v) => { const m = mat(v.length, v.length); v.forEach((x, i) => (m[i][i] = x)); return m; };

function xyah(b) { const w = b[2] - b[0], h = b[3] - b[1]; return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w / Math.max(h, 1e-6), h]; }

class Track {
  constructor(det, id, frame, activated) {
    const z = xyah(det.box), h = z[3];
    this.mean = [...z, 0, 0, 0, 0];
    this.cov = diag([2 * WP * h, 2 * WP * h, 1e-2, 2 * WP * h, 10 * WV * h, 10 * WV * h, 1e-5, 10 * WV * h].map((s) => s * s));
    this.id = id; this.det = det; this.score = det.conf;
    this.state = "tracked"; this.activated = activated; this.lastFrame = frame;
  }
  predict() {
    const m = this.mean.slice();
    if (this.state !== "tracked") m[7] = 0;
    const h = m[3];
    const Q = diag([WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h].map((s) => s * s));
    this.mean = mul(F, m.map((x) => [x])).map((r) => r[0]);
    const P = mul(mul(F, this.cov), T(F));
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) P[i][j] += Q[i][j];
    this.cov = P;
  }
  update(det, frame) {
    const z = xyah(det.box), h = this.mean[3];
    const R = diag([WP * h, WP * h, 1e-1, WP * h].map((s) => s * s));
    const PHt = mul(this.cov, T(Hm));
    const S = mul(Hm, PHt); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) S[i][j] += R[i][j];
    const K = mul(PHt, inv4(S));
    const y = z.map((v, i) => v - this.mean[i]);
    this.mean = this.mean.map((v, i) => v + K[i].reduce((s, k, j) => s + k * y[j], 0));
    const KS = mul(K, S), KSKt = mul(KS, T(K));
    this.cov = this.cov.map((r, i) => r.map((v, j) => v - KSKt[i][j]));
    this.det = det; this.score = det.conf; this.state = "tracked"; this.activated = true; this.lastFrame = frame;
  }
  get box() {
    const [x, y, a, h] = this.mean, w = a * h;
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
  }
}

function iouDist(tracks, dets) {
  return tracks.map((t) => dets.map((d) => {
    const a = t.box, b = d.box;
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const i = ix * iy, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    const iou = u > 0 ? i / u : 0;
    return 1 - iou * d.conf;                 // fuse_score
  }));
}
function assign(cost, thr) {
  const pairs = linearSumAssignment(cost).filter(([i, j]) => cost[i][j] <= thr);
  const mi = new Set(pairs.map((p) => p[0])), mj = new Set(pairs.map((p) => p[1]));
  return { pairs, ut: cost.map((_, i) => i).filter((i) => !mi.has(i)), ud: (cost[0] || []).map((_, j) => j).filter((j) => !mj.has(j)) };
}

export class ByteTracker {
  constructor(cfg = {}) { this.cfg = { ...CFG, ...cfg }; this.tracked = []; this.lost = []; this.frame = 0; this.nextId = 1; }

  /** dets: [{box, conf, ...}] of one sampled frame -> [{tid, det}] for active tracks matched now */
  update(dets) {
    const c = this.cfg, f = ++this.frame;
    const first = dets.filter((d) => d.conf >= c.high), second = dets.filter((d) => d.conf > c.low && d.conf < c.high);
    const unconfirmed = this.tracked.filter((t) => !t.activated);
    const tracked = this.tracked.filter((t) => t.activated);
    const pool = [...tracked, ...this.lost];
    pool.forEach((t) => t.predict());
    const out = [], nowTracked = [];

    let a = pool.length && first.length ? assign(iouDist(pool, first), c.match) : { pairs: [], ut: pool.map((_, i) => i), ud: first.map((_, j) => j) };
    for (const [i, j] of a.pairs) { pool[i].update(first[j], f); nowTracked.push(pool[i]); }
    const remPool = a.ut.map((i) => pool[i]).filter((t) => t.state === "tracked");
    const remFirst = a.ud.map((j) => first[j]);

    const b = remPool.length && second.length ? assign(iouDist(remPool, second), 0.5) : { pairs: [], ut: remPool.map((_, i) => i), ud: [] };
    for (const [i, j] of b.pairs) { remPool[i].update(second[j], f); nowTracked.push(remPool[i]); }
    for (const i of b.ut) remPool[i].state = "lost";

    const u = unconfirmed.length && remFirst.length ? assign(iouDist(unconfirmed, remFirst), 0.7) : { pairs: [], ut: unconfirmed.map((_, i) => i), ud: remFirst.map((_, j) => j) };
    for (const [i, j] of u.pairs) { unconfirmed[i].update(remFirst[j], f); nowTracked.push(unconfirmed[i]); }
    const newDets = u.ud.map((j) => remFirst[j]).filter((d) => d.conf >= c.newTrack);
    for (const d of newDets) nowTracked.push(new Track(d, this.nextId++, f, f === 1));

    const lost = [...this.lost.filter((t) => t.state === "lost" && !nowTracked.includes(t)), ...pool.filter((t) => t.state === "lost" && !this.lost.includes(t))];
    this.lost = lost.filter((t) => f - t.lastFrame <= c.buffer);
    this.tracked = nowTracked;
    for (const t of nowTracked) if (t.activated && t.lastFrame === f) out.push({ tid: t.id, det: t.det });
    return out;
  }
}
