// Offline identity resolution (port of vt/identity.py): calibrate a per-video similarity
// threshold, split tracklets at colour swaps, stitch tracklets into identities.
// dets: array of {frame, t, tid, box, conf, kpts, feat, occ}; step: analysis frame step.

import { boxIou, clamp, median, percentile } from "./util.js";
import { dot, normalizeMean, weightedMean } from "./appearance.js";

const CLEAN_OCC = 0.3, SPLIT_WIN = 8, DUP_MAX_S = 1.5, DUP_IOU = 0.4;

const clean = (dets, rows) => rows.filter((r) => dets[r].occ < CLEAN_OCC);

function makeTracklet(dets, rows, tids) {
  const c = clean(dets, rows), use = c.length >= 2 ? c : rows;
  return { rows, tids: new Set(tids), feat: normalizeMean(use.map((r) => dets[r].feat)) };
}

function trackletsFromTids(dets) {
  const by = new Map();
  dets.forEach((d, r) => { if (d.tid >= 0) { if (!by.has(d.tid)) by.set(d.tid, []); by.get(d.tid).push(r); } });
  return [...by.keys()].sort((a, b) => a - b).map((tid) => {
    const rows = by.get(tid).sort((a, b) => dets[a].frame - dets[b].frame);
    return makeTracklet(dets, rows, [tid]);
  });
}

function windowMeans(dets, tracklets, step) {
  const out = new Map();
  tracklets.forEach((tr, k) => {
    const rows = clean(dets, tr.rows), buckets = new Map();
    for (const r of rows) { const b = Math.floor(dets[r].frame / (step * SPLIT_WIN)); if (!buckets.has(b)) buckets.set(b, []); buckets.get(b).push(r); }
    for (const [b, rr] of buckets) if (rr.length >= SPLIT_WIN / 2) out.set(`${k}:${b}`, { k, b, f: normalizeMean(rr.map((r) => dets[r].feat)) });
  });
  return [...out.values()];
}

export function calibrate(dets, tracklets, step) {
  const wm = windowMeans(dets, tracklets, step), same = [], diff = [];
  for (let i = 0; i < wm.length; i++) for (let j = i + 1; j < wm.length; j++) {
    if (wm[i].k === wm[j].k) same.push(dot(wm[i].f, wm[j].f));
    else if (wm[i].b === wm[j].b) diff.push(dot(wm[i].f, wm[j].f));
  }
  const sameLo = same.length >= 10 ? percentile(same, 5) : 0.75;
  const diffHi = diff.length >= 5 ? percentile(diff, 95) : 0.65;
  return { threshold: clamp((sameLo + diffHi) / 2, 0.55, 0.85), same_p5: sameLo, diff_p95: diffHi, separable: sameLo > diffHi };
}

function splitOnSwap(dets, tracklets, thr) {
  const out = [], stack = [...tracklets];
  let splits = 0;
  while (stack.length) {
    const tr = stack.pop();
    const rows = clean(dets, tr.rows);
    if (rows.length < 2 * SPLIT_WIN + 2) { out.push(tr); continue; }
    const f = rows.map((r) => dets[r].feat), frames = rows.map((r) => dets[r].frame);
    let best = null;
    for (let i = SPLIT_WIN; i < rows.length - SPLIT_WIN; i++) {
      const before = normalizeMean(f.slice(i - SPLIT_WIN, i)), after = normalizeMean(f.slice(i, i + SPLIT_WIN));
      const sOwn = dot(before, after);
      if (sOwn >= thr) continue;
      const lo = frames[i - SPLIT_WIN];
      let sOther = 0;
      for (const other of [...tracklets, ...out, ...stack]) {
        if (other === tr || [...other.tids].some((t) => tr.tids.has(t))) continue;
        const of = clean(dets, other.rows).filter((r) => dets[r].frame >= lo && dets[r].frame < frames[i]);
        if (of.length >= 2) sOther = Math.max(sOther, dot(normalizeMean(of.map((r) => dets[r].feat)), after));
      }
      const score = sOther - sOwn;
      if (score > 0.02 && (!best || score > best.score)) best = { score, i };
    }
    if (!best) { out.push(tr); continue; }
    const cut = frames[best.i];
    const a = tr.rows.filter((r) => dets[r].frame < cut), b = tr.rows.filter((r) => dets[r].frame >= cut);
    if (a.length < 3 || b.length < 3) { out.push(tr); continue; }
    splits++;
    stack.push(makeTracklet(dets, a, tr.tids), makeTracklet(dets, b, tr.tids));
  }
  return { pieces: out, splits };
}

function centerH(d) { const [x1, y1, x2, y2] = d.box; return [(x1 + x2) / 2, (y1 + y2) / 2, y2 - y1]; }

function duplicateOverlap(dets, last, tr) {
  const fa = new Map(last.rows.map((r) => [dets[r].frame, r]));
  const pairs = tr.rows.filter((r) => fa.has(dets[r].frame)).map((r) => [fa.get(dets[r].frame), r]);
  if (!pairs.length) return null;
  const span = dets[pairs[pairs.length - 1][1]].t - dets[pairs[0][1]].t;
  if (span > DUP_MAX_S || dets[last.rows[last.rows.length - 1]].t > dets[pairs[pairs.length - 1][1]].t + 0.2) return null;
  return pairs.reduce((s, [a, b]) => s + boxIou(dets[a].box, dets[b].box), 0) / pairs.length;
}

function stitch(dets, tracklets, thr, maxGap = 8.0) {
  const sorted = [...tracklets].sort((a, b) => dets[a.rows[0]].frame - dets[b.rows[0]].frame);
  const idents = [];
  for (const tr of sorted) {
    const d0 = dets[tr.rows[0]], t0 = d0.t, [cx0, cy0, h0] = centerH(d0);
    let best = -1, bestS = thr;
    idents.forEach((ident, k) => {
      const last = ident[ident.length - 1], dl = dets[last.rows[last.rows.length - 1]], tEnd = dl.t;
      if (tEnd >= t0) { const iou = duplicateOverlap(dets, last, tr); if (iou === null || iou < DUP_IOU) return; }
      const gap = Math.max(0, t0 - tEnd);
      if (gap > maxGap) return;
      const [cx1, cy1, h1] = centerH(dl), h = Math.max(h0, h1, 1);
      if (Math.hypot(cx0 - cx1, cy0 - cy1) / h > 0.6 + 1.5 * gap) return;
      const recent = ident.slice(-3);
      const s = dot(weightedMean(recent.map((p) => p.feat), recent.map((p) => Math.max(p.rows.length, 1))), tr.feat);
      if (s > bestS) { best = k; bestS = s; }
    });
    if (best < 0) idents.push([tr]); else idents[best].push(tr);
  }
  return idents;
}

/** -> {ident: Int32Array per det, identities: [{id, rows, presence, medianH, tFirst, tLast, repRow}], report} */
export function resolve(dets, nSampleFrames, step) {
  const base = trackletsFromTids(dets);
  const cal = calibrate(dets, base, step);
  const { pieces, splits } = splitOnSwap(dets, base, cal.threshold);
  const groups = stitch(dets, pieces, cal.threshold);
  const key = (g) => { const r0 = Math.min(...g.map((p) => p.rows[0])); return [Math.round(dets[r0].t * 10) / 10, dets[r0].box[0]]; };
  groups.sort((a, b) => { const ka = key(a), kb = key(b); return ka[0] - kb[0] || ka[1] - kb[1]; });
  const ident = new Int32Array(dets.length).fill(-1), identities = [];
  groups.forEach((g, gi) => {
    const id = gi + 1;
    let rows = g.flatMap((p) => p.rows).sort((a, b) => a - b);
    // duplicate hand-over: keep the more confident detection per frame
    const byFrame = new Map();
    for (const r of rows) { const f = dets[r].frame, cur = byFrame.get(f); if (cur === undefined || dets[r].conf > dets[cur].conf) byFrame.set(f, r); }
    rows = [...byFrame.values()].sort((a, b) => a - b);
    rows.forEach((r) => (ident[r] = id));
    const hs = rows.map((r) => dets[r].box[3] - dets[r].box[1]);
    let rep = rows[0], repScore = -1;
    rows.forEach((r, i) => { const s = hs[i] * dets[r].conf * (dets[r].occ < CLEAN_OCC); if (s > repScore) { repScore = s; rep = r; } });
    identities.push({
      id, rows, nPieces: g.length, presence: byFrame.size / Math.max(nSampleFrames, 1),
      medianH: median(hs), tFirst: dets[rows[0]].t, tLast: dets[rows[rows.length - 1]].t, repRow: rep,
    });
  });
  return { ident, identities, report: { calibration: cal, trackerIds: base.length, pieces: pieces.length, splits, identities: identities.length, stitches: groups.reduce((s, g) => s + Math.max(0, g.length - 1), 0) } };
}

export function autoTargets(identities, minPresence = 0.25, relHeight = 0.55) {
  let cand = identities.filter((i) => i.presence >= minPresence);
  if (!cand.length) cand = [...identities].sort((a, b) => b.presence - a.presence).slice(0, 1);
  const hmax = Math.max(...cand.map((i) => i.medianH));
  return cand.filter((i) => i.medianH >= relHeight * hmax).map((i) => i.id);
}
