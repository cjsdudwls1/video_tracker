// YOLO11-pose (ONNX export, 1x3x640x640 input, output 1x56xN) pre/post-processing.
// Output rows: cx, cy, w, h, person score, then 17 keypoints x (x, y, visibility) - already
// sigmoid-decoded by the exported head.

export const INPUT = 640;

/** Letterbox geometry like ultralytics LetterBox (centred, pad value 114). */
export function letterbox(W, H, size = INPUT) {
  const r = Math.min(size / W, size / H);
  const nw = Math.round(W * r), nh = Math.round(H * r);
  const left = Math.round((size - nw) / 2 - 0.1), top = Math.round((size - nh) / 2 - 0.1);
  return { r, nw, nh, left, top, size };
}

/** RGBA pixels of the letterboxed image -> CHW float32 in [0, 1] */
export function toTensorData(rgba, size = INPUT) {
  const n = size * size, out = new Float32Array(3 * n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = rgba[p] / 255;
    out[n + i] = rgba[p + 1] / 255;
    out[2 * n + i] = rgba[p + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = ix * iy;
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}

/**
 * out: Float32Array of length 56*N (channel-major). Returns detections in source pixels:
 * [{box:[x1,y1,x2,y2], conf, kpts: Float32Array(51)}], sorted by confidence.
 */
export function decode(out, N, lb, { conf = 0.25, iouThr = 0.7, maxDet = 100 } = {}) {
  const cand = [];
  for (let i = 0; i < N; i++) {
    const s = out[4 * N + i];
    if (s < conf) continue;
    const cx = out[i], cy = out[N + i], w = out[2 * N + i], h = out[3 * N + i];
    cand.push({ i, s, b: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
  }
  cand.sort((a, b) => b.s - a.s);
  const keep = [];
  for (const c of cand) {
    if (keep.length >= maxDet) break;
    if (keep.every((k) => iou(k.b, c.b) <= iouThr)) keep.push(c);
  }
  const un = (x, off) => (x - off) / lb.r;
  return keep.map(({ i, s, b }) => {
    const kpts = new Float32Array(51);
    for (let k = 0; k < 17; k++) {
      kpts[3 * k] = un(out[(5 + 3 * k) * N + i], lb.left);
      kpts[3 * k + 1] = un(out[(6 + 3 * k) * N + i], lb.top);
      kpts[3 * k + 2] = out[(7 + 3 * k) * N + i];
    }
    return { box: [un(b[0], lb.left), un(b[1], lb.top), un(b[2], lb.left), un(b[3], lb.top)], conf: s, kpts };
  });
}
