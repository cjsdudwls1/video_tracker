// Audio for beat tracking: the source AAC track (already demuxed by media.js) -> mono float32 at
// 22050 Hz. WebCodecs AudioDecoder when the browser has it; otherwise (older iPhones / in-app
// browsers) the raw AAC frames are wrapped as ADTS and decoded with Web Audio's decodeAudioData.
// Both resample with an OfflineAudioContext (the browser's own resampler).

const OAC = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;

async function readRange(blob, start, end) { return new Uint8Array(await blob.slice(start, end).arrayBuffer()); }

/** raw AAC frames, in runs of consecutive bytes */
async function* aacFrames(mp4) {
  const a = mp4.audio;
  for (let i = 0; i < a.samples.length; i += 256) {
    const run = a.samples.slice(i, i + 256);
    const lo = Math.min(...run.map((s) => s.offset)), hi = Math.max(...run.map((s) => s.offset + s.size));
    const buf = await readRange(mp4.blob, lo, hi);
    for (const s of run) yield { s, data: buf.subarray(s.offset - lo, s.offset - lo + s.size) };
  }
}

async function viaAudioDecoder(mp4) {
  const a = mp4.audio;
  if (typeof AudioDecoder === "undefined") return null;
  const cfg = { codec: a.codec, sampleRate: a.sampleRate, numberOfChannels: a.channels, description: a.asc };
  const sup = await AudioDecoder.isConfigSupported(cfg).catch(() => ({ supported: false }));
  if (!sup.supported) return null;
  const parts = [];
  let err = null, sr = a.sampleRate, total = 0, tDecode = performance.now();
  const dec = new AudioDecoder({
    output: (ad) => {
      try {
        const n = ad.numberOfFrames, ch = ad.numberOfChannels, mono = new Float32Array(n), tmp = new Float32Array(n);
        for (let c = 0; c < ch; c++) { ad.copyTo(tmp, { planeIndex: c, format: "f32-planar" }); for (let i = 0; i < n; i++) mono[i] += tmp[i] / ch; }
        sr = ad.sampleRate; parts.push(mono); total += n;
      } catch (e) { err = e; }
      ad.close();
    },
    error: (e) => { err = e; },
  });
  dec.configure(cfg);
  for await (const { s, data } of aacFrames(mp4)) {
    // AAC frames are tiny (a minute is ~2600 of them, ~1 MB): queue them all, no throttling
    dec.decode(new EncodedAudioChunk({ type: "key", timestamp: Math.round((s.cts / a.timescale) * 1e6), duration: Math.round((s.duration / a.timescale) * 1e6), data }));
    if (err) break;
  }
  await dec.flush().catch((e) => { err = err || e; });
  dec.close();
  if (err || !total) return null;
  tDecode = performance.now() - tDecode;
  const y = new Float32Array(total);
  let o = 0; for (const p of parts) { y.set(p, o); o += p.length; }
  return { y, sr, path: "AudioDecoder", decodeMs: tDecode };
}

const SR_INDEX = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
function adtsHeaderFields(asc, sampleRate, channels) {
  let aot = asc[0] >> 3, fi = ((asc[0] & 7) << 1) | (asc[1] >> 7), ch = (asc[1] >> 3) & 15;
  if (fi === 15) { fi = SR_INDEX.indexOf(sampleRate); ch = channels; }
  if (aot < 1 || aot > 4) aot = 2;                 // HE-AAC etc.: signal the LC core
  if (fi < 0) fi = 4;
  return { profile: aot - 1, fi, ch: ch || channels };
}

async function viaDecodeAudioData(mp4) {
  if (!OAC) return null;
  const a = mp4.audio, { profile, fi, ch } = adtsHeaderFields(a.asc, a.sampleRate, a.channels);
  let size = 0; for (const s of a.samples) size += s.size + 7;
  const out = new Uint8Array(size);
  let o = 0;
  for await (const { data } of aacFrames(mp4)) {
    const len = data.length + 7;
    out.set([0xff, 0xf1, (profile << 6) | (fi << 2) | ((ch >> 2) & 1), ((ch & 3) << 6) | (len >> 11), (len >> 3) & 0xff, ((len & 7) << 5) | 0x1f, 0xfc], o);
    out.set(data, o + 7); o += len;
  }
  const td = performance.now(), ctx = new OAC(1, 1, 22050);
  const buf = await new Promise((res, rej) => { const p = ctx.decodeAudioData(out.buffer, res, rej); if (p && p.then) p.then(res, rej); });
  const n = buf.length, y = new Float32Array(n), C = buf.numberOfChannels;
  for (let c = 0; c < C; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) y[i] += d[i] / C; }
  return { y, sr: buf.sampleRate, path: "decodeAudioData", decodeMs: performance.now() - td };
}

async function resample(y, sr, to) {
  if (sr === to) return y;
  const n = Math.ceil((y.length * to) / sr), ctx = new OAC(1, n, to);
  const b = ctx.createBuffer(1, y.length, sr);
  b.getChannelData(0).set(y);
  const src = ctx.createBufferSource();
  src.buffer = b; src.connect(ctx.destination); src.start(0);
  const r = await new Promise((res, rej) => { ctx.oncomplete = (e) => res(e.renderedBuffer); const p = ctx.startRendering(); if (p && p.then) p.then(res, rej); });
  return r.getChannelData(0).slice(0, n);
}

/**
 * Mono samples of the source audio at `to` Hz: {y, path, ms} or null (no audio / not decodable).
 * ?audio=adts forces the Web Audio fallback (testing).
 */
export async function decodeAudioMono(mp4, to = 22050, force = new URLSearchParams(location.search).get("audio")) {
  if (!mp4.audio) return null;
  const t0 = performance.now();
  let r = null;
  if (force !== "adts") r = await viaAudioDecoder(mp4).catch(() => null);
  if (!r) r = await viaDecodeAudioData(mp4).catch(() => null);
  if (!r) return null;
  // put sample 0 at presentation time 0: drop the encoder priming the edit list skips (unless the
  // decoder already dropped some: compare with the expected length), pad an edit-list delay
  const a = mp4.audio, expected = a.samples.reduce((p, s) => p + s.duration, 0) / a.timescale;
  const missing = Math.max(0, expected - r.y.length / r.sr), off = a.offset || 0;
  let y0 = r.y;
  if (off < 0) y0 = r.y.subarray(Math.min(r.y.length, Math.round(Math.max(0, -off - missing) * r.sr)));
  else if (off > 0) { y0 = new Float32Array(r.y.length + Math.round(off * r.sr)); y0.set(r.y, y0.length - r.y.length); }
  const t1 = performance.now();
  const y = await resample(y0, r.sr, to);
  return { y, path: r.path, ms: performance.now() - t0, decodeMs: r.decodeMs, resampleMs: performance.now() - t1, droppedMs: Math.round((r.y.length - y0.length) / r.sr * 1000), decoderMissingMs: Math.round(missing * 1000) };
}
