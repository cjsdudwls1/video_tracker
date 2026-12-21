// core/beats.js vs librosa (the server's vt/signals.music_beats), on the same samples: both decode
// with ffmpeg to mono float32 at 22050 Hz (vt/video.load_audio).
//   python ondevice/test/beats_ref.py clip.mp4 out/clip_beats.json
//   node ondevice/test/beats_compare.mjs clip.mp4 out/clip_beats.json
// Optional third argument: a JSON array of beat times from elsewhere (e.g. the page's
// window.__vt.beats.times, browser decoding) compared with the same reference.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { onsetStrength, beatTrack, musicBeats, beatMarkers, tempo, SR } from "../core/beats.js";

const [src, refPath, otherPath] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(refPath, "utf8"));
const raw = execFileSync("ffmpeg", ["-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", String(SR), "-f", "f32le", "-"], { maxBuffer: 1 << 30 });
const y = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);

const med = (a) => { const s = [...a].sort((p, q) => p - q); return s.length ? s[s.length >> 1] : NaN; };
const nearest = (t, arr) => arr.reduce((m, v) => Math.min(m, Math.abs(v - t)), Infinity);
function vs(name, times, bpm) {
  const d = times.map((t) => nearest(t, ref.times));
  const back = ref.times.map((t) => nearest(t, times));
  console.log(`${name}: tempo ${bpm.toFixed(2)} vs ${ref.tempo.toFixed(2)} (err ${(bpm - ref.tempo).toFixed(2)}), beats ${times.length} vs ${ref.times.length},`,
    `median |dt| ${(med(d) * 1000).toFixed(1)} ms, within 50 ms: ${((d.filter((v) => v <= 0.05).length / Math.max(d.length, 1)) * 100).toFixed(0)}%`,
    `(librosa beats found: ${((back.filter((v) => v <= 0.05).length / Math.max(back.length, 1)) * 100).toFixed(0)}%)`);
}

console.log(`samples ${y.length} (librosa ${ref.n_samples})`);
let t0 = performance.now();
const env = onsetStrength(y);
const tEnv = performance.now() - t0;
let num = 0, den = 0, maxd = 0;
const n = Math.min(env.length, ref.env.length);
for (let i = 0; i < n; i++) { num += Math.abs(env[i] - ref.env[i]); den += Math.abs(ref.env[i]); maxd = Math.max(maxd, Math.abs(env[i] - ref.env[i])); }
console.log(`onset env: ${env.length} frames vs ${ref.env.length}, mean rel |diff| ${(num / den).toExponential(2)}, max |diff| ${maxd.toExponential(2)} (${tEnv.toFixed(0)} ms)`);
t0 = performance.now();
const bpm = tempo(env);
const tTempo = performance.now() - t0;
console.log(`tempo(): ${bpm.toFixed(2)} vs librosa tempo() ${ref.tempo_fn.toFixed(2)} (${tTempo.toFixed(0)} ms)`);
// tracker on librosa's own envelope isolates the DP from the spectrogram
const fr = beatTrack(Float64Array.from(ref.env));
vs("beat_track on librosa env", fr.frames.map((f) => (f * 512) / SR), fr.bpm);
t0 = performance.now();
const B = musicBeats(y);
const tAll = performance.now() - t0;
vs("musicBeats (full JS)", B.times, B.tempo);
const ds = B.times.map((t, i) => { const j = ref.times.findIndex((u) => Math.abs(u - t) < 1e-3); return j >= 0 ? Math.abs(B.strength[i] - ref.strength[j]) : null; }).filter((v) => v !== null);
console.log(`strength |diff| on shared beats: median ${med(ds).toFixed(4)}, max ${Math.max(...ds).toFixed(4)} (n=${ds.length}); total ${tAll.toFixed(0)} ms for ${(y.length / SR).toFixed(1)} s audio`);
const mk = beatMarkers(B), tiers = [0, 1, 2, 3].map((k) => mk.filter((m) => m.tier === k).length);
console.log(`tiers 0..3: ${tiers.join(" / ")}`);
if (otherPath) {
  const o = JSON.parse(readFileSync(otherPath, "utf8"));
  vs(`other (${otherPath})`, o.times, o.tempo);
}
