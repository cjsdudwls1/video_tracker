// Media plumbing for the on-device pipeline: MP4 demux (mp4box, only the moov box is parsed;
// sample bytes are read from the File on demand so a 4K clip never sits in memory twice),
// display rotation, WebCodecs decode/encode, MP4 mux (mp4-muxer) with the original audio copied.

let MP4BOX = null;
export function setMp4box(mod) { MP4BOX = mod; }

async function readRange(blob, start, end) { return new Uint8Array(await blob.slice(start, end).arrayBuffer()); }

/** Top-level boxes in file order (works with moov at the end, as phones write it). */
async function scanBoxes(blob) {
  const out = [];
  let pos = 0;
  while (pos + 8 <= blob.size) {
    const h = await readRange(blob, pos, Math.min(pos + 16, blob.size));
    const dv = new DataView(h.buffer);
    let size = dv.getUint32(0);
    const type = String.fromCharCode(h[4], h[5], h[6], h[7]);
    if (size === 1) size = Number(dv.getBigUint64(8));
    else if (size === 0) size = blob.size - pos;
    if (size < 8) break;
    out.push({ type, pos, size });
    pos += size;
  }
  return out;
}

function boxPayload(box, M) {               // avcC / hvcC / vpcC / av1C -> decoder description
  const s = new M.DataStream(undefined, 0, M.Endianness.BIG_ENDIAN);
  box.write(s);
  return new Uint8Array(s.buffer, 8);         // drop the 8-byte box header
}

/** ISO track matrix -> rotation (deg, clockwise) */
function rotationOf(m) {
  const a = m[0] / 65536, b = m[1] / 65536;
  return ((Math.round((Math.atan2(b, a) * 180) / Math.PI) % 360) + 360) % 360;
}

export async function openMp4(blob) {
  const M = MP4BOX;
  const boxes = await scanBoxes(blob);
  if (!boxes.some((b) => b.type === "moov")) throw new Error("MP4/MOV 파일이 아니거나 손상된 파일이에요 (moov 없음)");
  const file = M.createFile();
  file.discardMdatData = true;
  let info = null;
  file.onReady = (i) => { info = i; };
  // feed every top-level box in order, but only the header of the media data: the parser walks
  // the file sequentially, and the sample bytes are read later straight from the File
  for (const b of boxes) {
    const bytes = await readRange(blob, b.pos, b.type === "mdat" ? b.pos + Math.min(16, b.size) : b.pos + b.size);
    file.appendBuffer(M.MP4BoxBuffer.fromArrayBuffer(bytes.buffer, b.pos));
  }
  file.flush();
  if (!info) throw new Error("영상 정보를 읽지 못했어요");
  const vt = info.videoTracks[0];
  if (!vt) throw new Error("영상 트랙이 없어요");
  const vtrak = file.getTrackById(vt.id), ventry = vtrak.mdia.minf.stbl.stsd.entries[0];
  let description;
  for (const k of ["avcC", "hvcC", "vpcC", "av1C"]) if (ventry[k]) description = boxPayload(ventry[k], M);
  const vs = vtrak.samples.map((s) => ({ offset: s.offset, size: s.size, cts: s.cts, dts: s.dts, duration: s.duration, sync: s.is_sync }));
  const ts = vt.timescale;
  // presentation order -> frame index (B-frames: decode order != display order)
  const pres = vs.map((s, i) => [s.cts, i]).sort((a, b) => a[0] - b[0]);
  const rot = rotationOf(vt.matrix);
  const cw = vt.video.width, ch = vt.video.height;
  const [W, H] = rot % 180 ? [ch, cw] : [cw, ch];
  const durS = (pres[pres.length - 1][0] - pres[0][0] + vs[pres[pres.length - 1][1]].duration) / ts;
  let audio = null;
  const at = info.audioTracks[0];
  if (at) {
    const atrak = file.getTrackById(at.id), aentry = atrak.mdia.minf.stbl.stsd.entries[0];
    const asc = aentry.esds?.esd?.descs?.[0]?.descs?.[0]?.data;
    if (at.codec.startsWith("mp4a") && asc) {
      // edit list: empty edits delay the track, the first media_time skips the AAC encoder priming
      // (phones write 2112 samples, ~48 ms). presentation time = cts / timescale + offset
      let delay = 0, skip = 0;
      for (const e of atrak.edts?.elst?.entries || []) {
        if (e.media_time === -1) delay += Number(e.segment_duration) / (info.timescale || 1);
        else { skip = Number(e.media_time) / at.timescale; break; }
      }
      audio = {
        codec: at.codec, sampleRate: at.audio.sample_rate, channels: at.audio.channel_count, timescale: at.timescale, asc: new Uint8Array(asc), offset: delay - skip,
        samples: atrak.samples.map((s) => ({ offset: s.offset, size: s.size, cts: s.cts, duration: s.duration })),
      };
    }
  }
  return {
    blob, codec: vt.codec, codedWidth: cw, codedHeight: ch, description, rotation: rot, W, H,
    nFrames: vs.length, fps: vs.length / durS, duration: durS, timescale: ts, samples: vs, firstCts: pres[0][0], audio,
  };
}

/** 2D transform (a,b,c,d,e,f for setTransform) mapping coded pixels -> display pixels */
export function displayTransform(mp4) {
  const { rotation: r, codedWidth: w, codedHeight: h } = mp4;
  if (r === 90) return [0, 1, -1, 0, h, 0];
  if (r === 180) return [-1, 0, 0, -1, w, h];
  if (r === 270) return [0, -1, 1, 0, 0, w];
  return [1, 0, 0, 1, 0, 0];
}

/**
 * Decode-order sample span needed for presentation frames [i0, i1): from the last sync sample at or
 * before frame i0 to the last sample shown before i1; idxOf maps a frame timestamp (us) to its
 * presentation index. Also the presentation times (s, from the first frame) of i0 and i1.
 */
export function sampleRange(mp4, [i0, i1]) {
  const S = mp4.samples, ts = mp4.timescale;
  const order = S.map((s, j) => j).sort((a, b) => S[a].cts - S[b].cts);   // presentation index -> decode index
  const pres = new Int32Array(S.length);
  order.forEach((j, p) => (pres[j] = p));
  let first = 0, last = 0;
  for (let j = 0; j < S.length; j++) {
    if (S[j].sync && pres[j] <= i0) first = j;
    if (pres[j] < i1) last = j;
  }
  first = Math.min(first, last);
  const idxOf = new Map();
  for (let j = 0; j < S.length; j++) idxOf.set(Math.round(((S[j].cts - mp4.firstCts) / ts) * 1e6), pres[j]);
  const tAt = (p) => (p < S.length ? (S[order[p]].cts - mp4.firstCts) / ts : mp4.duration);
  return { first, last, idxOf, t0: tAt(i0), t1: tAt(i1) };
}

export async function decoderConfig(mp4) {
  const cfg = { codec: mp4.codec, codedWidth: mp4.codedWidth, codedHeight: mp4.codedHeight, hardwareAcceleration: "prefer-hardware" };
  if (mp4.description) cfg.description = mp4.description;
  for (const hw of ["prefer-hardware", "no-preference"]) {
    const c = { ...cfg, hardwareAcceleration: hw };
    const s = await VideoDecoder.isConfigSupported(c).catch(() => ({ supported: false }));
    if (s.supported) return c;
  }
  throw new Error(`이 브라우저가 이 영상 코덱(${mp4.codec})을 디코딩하지 못해요`);
}

/**
 * Decode every frame in presentation order; onFrame(index, VideoFrame) must close the frame
 * (it may be async; decoding is throttled so only a few frames are in flight).
 * range = [i0, i1): only these presentation frames (trim). Decoding starts at the last sync
 * sample at or before i0 and frames are identified by timestamp, so B-frames are fine.
 */
export async function decodeAll(mp4, onFrame, { onProgress, chunkBytes = 4 << 20, range = null } = {}) {
  const cfg = await decoderConfig(mp4);
  const ready = [];
  let err = null, wake = null;
  const dec = new VideoDecoder({
    output: (f) => { ready.push(f); if (wake) { wake(); wake = null; } },
    error: (e) => { err = e; if (wake) { wake(); wake = null; } },
  });
  dec.configure(cfg);
  const S = mp4.samples, ts = mp4.timescale;
  let next = 0, emitted = 0, stop = S.length;
  const usOf = (s) => Math.round(((s.cts - mp4.firstCts) / ts) * 1e6);
  let idxOf = null, total = mp4.nFrames;
  if (range) {
    const sub = sampleRange(mp4, range);
    next = sub.first; stop = sub.last + 1; idxOf = sub.idxOf; total = range[1] - range[0];
  }
  // frames come out in presentation order from the decoder; index them by arrival (or timestamp)
  const drain = async (keep) => {
    while (ready.length > keep) {
      const f = ready.shift();
      if (idxOf) {
        const i = idxOf.get(f.timestamp);
        if (i === undefined || i < range[0] || i >= range[1]) { f.close(); continue; }
        emitted++;
        await onFrame(i, f);
      } else await onFrame(emitted++, f);
      if (onProgress) onProgress(emitted / total);
    }
  };
  while (next < stop) {
    // read a run of consecutive samples in one slice
    let end = next, bytes = 0;
    const start = S[next].offset;
    while (end < stop && S[end].offset === start + bytes && bytes < chunkBytes) { bytes += S[end].size; end++; }
    const buf = await readRange(mp4.blob, start, start + bytes);
    let o = 0;
    for (let i = next; i < end; i++) {
      const s = S[i];
      const data = buf.subarray(o, o + s.size); o += s.size;
      dec.decode(new EncodedVideoChunk({ type: s.sync ? "key" : "delta", timestamp: usOf(s), duration: Math.round((s.duration / ts) * 1e6), data }));
      while (dec.decodeQueueSize > 6 || ready.length > 4) {
        if (err) throw err;
        if (ready.length) await drain(0);
        else await new Promise((r) => { wake = r; setTimeout(r, 50); });
      }
    }
    next = end;
    if (err) throw err;
  }
  await dec.flush();
  await drain(0);
  dec.close();
  return emitted;
}

export async function pickEncoder(width, height, fps) {
  const bitrate = Math.round(width * height * fps * 0.12);    // ~8 Mbps for 1080x1920@30
  const tries = [
    ["avc", "avc1.640033"], ["avc", "avc1.640028"], ["avc", "avc1.4d0033"], ["avc", "avc1.42003e"],
    ["hevc", "hvc1.1.6.L123.B0"], ["vp9", "vp09.00.40.08"],
  ];
  for (const [mux, codec] of tries) for (const hw of ["prefer-hardware", "no-preference"]) {
    const cfg = { codec, width, height, bitrate, framerate: fps, hardwareAcceleration: hw, latencyMode: "quality" };
    if (mux === "avc") cfg.avc = { format: "avc" };
    const s = await VideoEncoder.isConfigSupported(cfg).catch(() => ({ supported: false }));
    if (s.supported) return { mux, cfg };
  }
  throw new Error("이 브라우저는 영상 인코딩(WebCodecs)을 지원하지 않아요");
}

/** Copy the source AAC frames into the muxer unchanged, on the source's presentation timeline
 * (edit list applied: the muxer writes none, so the priming frames are left out instead of
 * playing ~48 ms of encoder delay). span = [t0, t1) seconds (trim). The output starts with the
 * frame whose presentation time is nearest t0 and the muxer puts it at 0, like the first video
 * frame, so A/V stays within half an AAC frame (~12 ms). */
export async function copyAudio(mp4, muxer, span = null) {
  const a = mp4.audio;
  if (!a) return;
  let first = true;
  const [t0, t1] = span || [0, Infinity], pt = (s) => s.cts / a.timescale + (a.offset || 0);
  let k0 = 0;
  a.samples.forEach((s, k) => { if (Math.abs(pt(s) - t0) < Math.abs(pt(a.samples[k0]) - t0)) k0 = k; });
  const all = a.samples.filter((s, k) => k >= k0 && pt(s) < t1 - 1e-6);
  if (!all.length) return;
  // the muxer starts the track at its first timestamp anyway, and refuses negative ones
  const shift = Math.min(Math.round(t0 * 1e6), Math.round(pt(all[0]) * 1e6));
  for (let i = 0; i < all.length; i += 256) {
    const run = all.slice(i, i + 256);
    const lo = Math.min(...run.map((s) => s.offset)), hi = Math.max(...run.map((s) => s.offset + s.size));
    const buf = await readRange(mp4.blob, lo, hi);
    for (const s of run) {
      const meta = first ? { decoderConfig: { codec: a.codec, sampleRate: a.sampleRate, numberOfChannels: a.channels, description: a.asc } } : undefined;
      muxer.addAudioChunkRaw(buf.slice(s.offset - lo, s.offset - lo + s.size), "key", Math.round(pt(s) * 1e6) - shift, Math.round((s.duration / a.timescale) * 1e6), meta);
      first = false;
    }
  }
}
