// Pure layout helpers (no browser APIs, so Node tests can import them):
//  stillCrop = the "가운데 · 고정" camera, coverage = how much of the followed dancers a plan shows.

import { aspectNum } from "./core/camera.js";
import { median, percentile } from "./core/util.js";

const RANGE_Q = 2;              // movement range = 2nd..98th percentile of the box edges (drops stray boxes)
const EDGE = 1.04;              // a padded crop gives the range 2% air on each side
const SLACK = 1.06;             // a range up to 6% larger than the widest crop is cut a little rather than padded

/**
 * A still camera that keeps the targets' whole movement range in view.
 * union: targetBoxes() output ([x1[], y1[], x2[], y2[]], NaN = not visible); zoom: the framing's zoom
 * (1 = widest crop); margin: the framing's room around the dancers (FRAMING value, null = wide).
 * The crop is at least the framing's size, centred on the range and kept inside the frame. When even the
 * widest crop cannot hold the range, it grows past the frame like "fit" (drawCrop pads with the blurred copy).
 * -> {cx, cy, w, h} in display px
 */
export function stillCrop(union, aspect, W, H, zoom = 1, margin = 1.7) {
  const a = aspectNum(aspect), hMax = Math.min(H, W / a), hFit = Math.max(H, W / a);
  const vis = [];
  for (let s = 0; s < union[0].length; s++) if (!Number.isNaN(union[0][s])) vis.push(s);
  if (!vis.length) return { cx: W / 2, cy: H / 2, w: hMax * a, h: hMax };
  const col = (k) => vis.map((s) => union[k][s]);
  const x1 = percentile(col(0), RANGE_Q), y1 = percentile(col(1), RANGE_Q);
  const x2 = percentile(col(2), 100 - RANGE_Q), y2 = percentile(col(3), 100 - RANGE_Q);
  // room around the range: the same air the follow camera leaves around one dancer at this framing
  const pad = (((margin || 1.7) - 1) / 2) * median(vis.map((s) => union[3][s] - union[1][s]));
  const soft = Math.max(hMax / Math.max(zoom || 1, 1), y2 - y1 + 2 * pad, (x2 - x1 + 2 * pad) / a);
  const range = Math.max(y2 - y1, (x2 - x1) / a);
  // the room shrinks to fit the frame; the range itself does not (then the crop grows past the frame)
  const h = range <= hMax * SLACK ? Math.min(soft, hMax) : Math.min(range * EDGE, hFit), w = h * a;
  const place = (c, sz, F) => (sz >= F ? F / 2 : Math.min(Math.max(c, sz / 2), F - sz / 2));
  return { cx: place((x1 + x2) / 2, w, W), cy: place((y1 + y2) / 2, h, H), w, h };
}

/**
 * How well a per-frame plan ({cx, cy, w, h} arrays over video frames) shows the targets.
 * -> {n, inside: share of analysed frames with the union box (almost) fully in the crop, mean: mean visible
 *     share of the box, worst, vertical / horizontal: frames cut at the top-bottom / at the sides}
 */
export function coverage(union, sampleFrames, plan) {
  let n = 0, full = 0, sum = 0, worst = 1, vertical = 0, horizontal = 0;
  sampleFrames.forEach((f, s) => {
    const x1 = union[0][s], y1 = union[1][s], x2 = union[2][s], y2 = union[3][s];
    if (Number.isNaN(x1)) return;
    const i = Math.min(f, plan.cx.length - 1);
    const L = plan.cx[i] - plan.w[i] / 2, R = plan.cx[i] + plan.w[i] / 2, T = plan.cy[i] - plan.h[i] / 2, B = plan.cy[i] + plan.h[i] / 2;
    const ix = Math.max(0, Math.min(x2, R) - Math.max(x1, L)), iy = Math.max(0, Math.min(y2, B) - Math.max(y1, T));
    const fr = (ix * iy) / Math.max(1, (x2 - x1) * (y2 - y1));
    n++; sum += fr; worst = Math.min(worst, fr);
    if (fr > 0.98) full++;
    else { if (y1 < T - 1 || y2 > B + 1) vertical++; if (x1 < L - 1 || x2 > R + 1) horizontal++; }
  });
  return { n, inside: n ? full / n : 1, mean: n ? sum / n : 1, worst: n ? worst : 1, vertical, horizontal };
}
