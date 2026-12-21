// Beat tracking off the main thread (core/beats.js is pure): mono float32 at 22050 Hz in, beats out.
import { musicBeats } from "./core/beats.js";

self.onmessage = (e) => {
  const t0 = performance.now();
  try { self.postMessage({ ok: true, beats: musicBeats(e.data), ms: performance.now() - t0 }); }
  catch (err) { self.postMessage({ ok: false, error: String(err && err.message || err) }); }
};
