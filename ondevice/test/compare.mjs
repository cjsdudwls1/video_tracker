// Node check of the JS port against the Python pipeline (out/js_ref/<video>.json from
// experiments/export_for_js.py).   node ondevice/test/compare.mjs <video> <path-to-highs.mjs>
import { readFileSync } from "node:fs";
import { resolve, autoTargets } from "../core/identity.js";
import { ByteTracker } from "../core/tracker.js";
import { targetBoxes, travelSpeed, planDraft, autoZoom } from "../core/camera.js";

const [video, highsPath] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(`out/js_ref/${video}.json`, "utf8"));
const { W, H, fps, n } = ref.info;
const highs = await (await import(highsPath)).default();
const dets = ref.dets.map((d) => ({ ...d, feat: Float32Array.from(d.feat), kpts: Float32Array.from(d.kpts) }));
const sf = ref.sample_frames;
const stats = (a) => { const s = [...a].sort((x, y) => x - y); return { mean: +(s.reduce((p, v) => p + v, 0) / s.length).toFixed(3), p95: +s[Math.floor(0.95 * (s.length - 1))].toFixed(3), max: +s[s.length - 1].toFixed(3) }; };

// 1) camera port with identical inputs (Python union + travel)
const pyUnion = ref.py.union.map((c) => Float64Array.from(c, (v) => (v < -1e8 ? NaN : v)));
let t0 = Date.now();
for (const [key, pp] of Object.entries(ref.py.plans)) {
  const [aspect, draft] = key.split(" ");
  const p = planDraft({ union: pyUnion, travel: Float64Array.from(ref.py.travel), sampleFrames: sf, fps, nFrames: n, W, H, aspect, draft, zoom: pp.zoom, highs });
  const dpos = p.cx.map((v, i) => Math.hypot(v - pp.cx[i], p.cy[i] - pp.cy[i]) / pp.h[i] * 100);
  const dz = p.h.map((v, i) => Math.abs(v / pp.h[i] - 1) * 100);
  console.log(`camera ${key}: pos diff % of crop`, stats(dpos), " zoom diff %", stats(dz));
}
console.log("camera planning time", Date.now() - t0, "ms for 6 plans");

// 2) signals from the Python identities
const pyIdent = Int32Array.from(ref.py.ident);
const u2 = targetBoxes(dets, pyIdent, ref.py.targets, sf, fps);
let du = []; for (let k = 0; k < 4; k++) for (let s = 0; s < sf.length; s++) if (!Number.isNaN(u2[k][s]) && !Number.isNaN(pyUnion[k][s])) du.push(Math.abs(u2[k][s] - pyUnion[k][s]));
const nanMismatch = u2[0].filter((v, s) => Number.isNaN(v) !== Number.isNaN(pyUnion[0][s])).length;
const tr = travelSpeed(u2, sf.map((f) => f / fps));
console.log("targetBoxes |diff| px", stats(du), "nan mismatches", nanMismatch, " travel max diff", Math.max(...tr.map((v, i) => Math.abs(v - ref.py.travel[i]))).toFixed(5));

// 3) identity resolve on the Python tracker ids (port check)
t0 = Date.now();
const r1 = resolve(dets, sf.length, ref.step);
const same = r1.ident.every((v, i) => v === pyIdent[i]);
console.log("identity on python tids: identical ident =", same, " targets js", autoTargets(r1.identities), "py", ref.py.targets, "cal", r1.report.calibration.threshold.toFixed(3), "py", ref.py.calibration.threshold, `(${Date.now() - t0} ms)`);

// 4) full JS chain: ByteTrack on raw detections -> identities -> compare with python identities
t0 = Date.now();
const trk = new ByteTracker(), byFrame = new Map();
dets.forEach((d) => { if (!byFrame.has(d.frame)) byFrame.set(d.frame, []); byFrame.get(d.frame).push(d); });
const jsDets = [];
for (const f of sf) {
  const ds = (byFrame.get(f) || []).map((d) => ({ ...d }));
  for (const { tid, det } of trk.update(ds)) jsDets.push({ ...det, tid });
}
const r2 = resolve(jsDets, sf.length, ref.step);
const jt = autoTargets(r2.identities);
// map js identities to python identities through the shared detection objects (same frame+box)
const keyOf = (d) => `${d.frame}:${d.box[0]}:${d.box[1]}`;
const pyOf = new Map(dets.map((d, i) => [keyOf(d), pyIdent[i]]));
let agree = 0, tot = 0, switches = 0;
for (const pid of ref.py.targets) {
  const seq = jsDets.map((d, i) => [d.frame, pyOf.get(keyOf(d)) === pid ? r2.ident[i] : null]).filter((x) => x[1] !== null && x[1] >= 0).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  if (!seq.length) continue;
  const cnt = new Map(); seq.forEach((v) => cnt.set(v, (cnt.get(v) || 0) + 1));
  agree += Math.max(...cnt.values()); tot += seq.length;
  for (let i = 1; i < seq.length; i++) if (seq[i] !== seq[i - 1]) switches++;
}
const big = (ids) => ids.identities.filter((i) => i.presence >= 0.03).length;
console.log(`js ByteTrack chain: tracker ids ${r2.report.trackerIds}, identities(>=3%) ${big(r2)} vs py ${ref.py.identities.filter((i) => i.presence >= 0.03).length}, targets ${jt.length} vs py ${ref.py.targets.length}, python-target consistency ${(100 * agree / tot).toFixed(1)}%, switches ${switches} (${Date.now() - t0} ms)`);
