// Music beat tracking (port of librosa 1.1 as used by vt/signals.py music_beats, sr 22050, hop 512):
//   onset_strength  = mean over 128 mel bands of the positive log-power (dB) spectral flux
//   tempo           = autocorrelation tempogram (8 s window) averaged over time, log-normal prior at 120 BPM
//   beat_track      = Ellis (2007) dynamic programming tracker, tightness 100, trailing/leading trim
// plus music_beats' strength per beat and beat_markers' tiers. Pure JS, no DOM: runs in a page,
// a worker or Node (test/beats_compare.mjs checks it against librosa).

export const SR = 22050;
export const HOP = 512;
const N_FFT = 2048;
const N_MELS = 128;

// ---------------------------------------------------------------- FFT (radix-2, in place)
function fftPlan(n) {
  const levels = Math.log2(n) | 0;
  if (1 << levels !== n) throw new Error("FFT size must be a power of 2");
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0, x = i; b < levels; b++, x >>= 1) r = (r << 1) | (x & 1); rev[i] = r; }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = Math.sin((2 * Math.PI * i) / n); }
  return { n, rev, cos, sin };
}

/** forward complex FFT of (re, im), in place */
function fft(P, re, im) {
  const { n, rev, cos, sin } = P;
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = i, k = 0; j < i + half; j++, k += step) {
        const l = j + half;
        const tre = re[l] * cos[k] + im[l] * sin[k];
        const tim = -re[l] * sin[k] + im[l] * cos[k];
        re[l] = re[j] - tre; im[l] = im[j] - tim;
        re[j] += tre; im[j] += tim;
      }
    }
  }
}

// ---------------------------------------------------------------- mel filterbank (Slaney, norm="slaney")
function hzToMel(f) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / logstep : f / fsp;
}
function melToHz(m) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return m >= minLogMel ? minLogHz * Math.exp(logstep * (m - minLogMel)) : fsp * m;
}
/** sparse rows: [{lo, w: Float64Array}] over the n_fft/2+1 bins */
function melBank(sr, nFft, nMels) {
  const nb = nFft / 2 + 1, fft = Float64Array.from({ length: nb }, (_, i) => (i * sr) / nFft);
  const m0 = hzToMel(0), m1 = hzToMel(sr / 2);
  const mf = Float64Array.from({ length: nMels + 2 }, (_, i) => melToHz(m0 + ((m1 - m0) * i) / (nMels + 1)));
  const rows = [];
  for (let m = 0; m < nMels; m++) {
    const enorm = 2 / (mf[m + 2] - mf[m]);
    let lo = -1, hi = -1;
    const w = new Float64Array(nb);
    for (let k = 0; k < nb; k++) {
      const lower = (fft[k] - mf[m]) / (mf[m + 1] - mf[m]), upper = (mf[m + 2] - fft[k]) / (mf[m + 2] - mf[m + 1]);
      const v = Math.max(0, Math.min(lower, upper));
      if (v > 0) { if (lo < 0) lo = k; hi = k; w[k] = v * enorm; }
    }
    rows.push(lo < 0 ? { lo: 0, w: new Float64Array(0) } : { lo, w: w.slice(lo, hi + 1) });
  }
  return rows;
}

// ---------------------------------------------------------------- onset strength
/**
 * librosa.onset.onset_strength(y, sr=22050, hop_length=512) with its defaults:
 * mel power spectrogram (n_fft 2048, centred, zero padded, periodic Hann) -> power_to_db(ref 1,
 * amin 1e-10, top_db 80) -> positive first difference, mean over bands -> shifted by
 * lag + n_fft // (2 hop) = 3 frames (zero padded at the start), same length as the spectrogram.
 */
export function onsetStrength(y) {
  const nFrames = 1 + Math.floor(y.length / HOP), pad = N_FFT / 2, nb = N_FFT / 2 + 1;
  const P = fftPlan(N_FFT), bank = melBank(SR, N_FFT, N_MELS);
  const win = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT));
  const S = new Float64Array(nFrames * N_MELS);          // dB, frame-major
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), pa = new Float64Array(nb), pb = new Float64Array(nb);
  const frameInto = (t, out) => { const s0 = t * HOP - pad; for (let i = 0; i < N_FFT; i++) { const j = s0 + i; out[i] = j >= 0 && j < y.length ? y[j] * win[i] : 0; } };
  let gmax = -Infinity;
  const melRow = (t, pw) => {
    for (let m = 0; m < N_MELS; m++) {
      const { lo, w } = bank[m];
      let acc = 0;
      for (let k = 0; k < w.length; k++) acc += w[k] * pw[lo + k];
      const db = 10 * Math.log10(Math.max(1e-10, acc));
      S[t * N_MELS + m] = db;
      if (db > gmax) gmax = db;
    }
  };
  // two real frames per complex FFT: a in re, b in im
  for (let t = 0; t < nFrames; t += 2) {
    frameInto(t, re);
    if (t + 1 < nFrames) frameInto(t + 1, im); else im.fill(0);
    fft(P, re, im);
    for (let k = 0; k < nb; k++) {
      const k2 = (N_FFT - k) % N_FFT;
      const ar = (re[k] + re[k2]) / 2, ai = (im[k] - im[k2]) / 2;      // A = (Z[k] + conj Z[N-k]) / 2
      const br = (im[k] + im[k2]) / 2, bi = (re[k2] - re[k]) / 2;      // B = (Z[k] - conj Z[N-k]) / 2i
      pa[k] = ar * ar + ai * ai; pb[k] = br * br + bi * bi;
    }
    melRow(t, pa);
    if (t + 1 < nFrames) melRow(t + 1, pb);
  }
  const floor = gmax - 80;
  for (let i = 0; i < S.length; i++) if (S[i] < floor) S[i] = floor;
  const env = new Float64Array(nFrames), shift = 1 + Math.floor(N_FFT / (2 * HOP));
  for (let j = 0; j + 1 < nFrames; j++) {
    let acc = 0;
    for (let m = 0; m < N_MELS; m++) { const d = S[(j + 1) * N_MELS + m] - S[j * N_MELS + m]; if (d > 0) acc += d; }
    if (j + shift < nFrames) env[j + shift] = acc / N_MELS;
  }
  return env;
}

// ---------------------------------------------------------------- tempo
/** librosa.feature.tempo(onset_envelope, sr, hop, start_bpm=120, std_bpm=1, ac_size=8, max_tempo=320) */
export function tempo(env, { startBpm = 120, stdBpm = 1, acSize = 8, maxTempo = 320 } = {}) {
  const win = Math.floor((acSize * SR) / HOP), n = env.length, half = Math.floor(win / 2);
  // linear_ramp padding to 0 on both sides
  const padded = new Float64Array(n + 2 * half);
  padded.set(env, half);
  if (n) for (let i = 0; i < half; i++) { padded[i] = (env[0] * i) / half; padded[half + n + i] = (env[n - 1] * (half - 1 - i)) / half; }
  const hann = Float64Array.from({ length: win }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win));
  let nfft = 1; while (nfft < 2 * win - 1) nfft <<= 1;
  const P = fftPlan(nfft), re = new Float64Array(nfft), im = new Float64Array(nfft);
  const mean = new Float64Array(win);
  // autocorrelation per frame via |FFT|^2 -> inverse FFT (as conj(FFT(conj))) ; normalised by lag 0 (norm=inf)
  for (let t = 0; t < n; t++) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < win; i++) re[i] = padded[t + i] * hann[i];
    fft(P, re, im);
    for (let k = 0; k < nfft; k++) { re[k] = re[k] * re[k] + im[k] * im[k]; im[k] = 0; }
    fft(P, re, im);                                    // real symmetric spectrum: forward == inverse * nfft
    const a0 = re[0] / nfft;
    if (a0 > 1e-300) for (let l = 0; l < win; l++) mean[l] += re[l] / nfft / a0;
  }
  for (let l = 0; l < win; l++) mean[l] /= Math.max(n, 1);
  let best = -1, bestV = -Infinity;
  for (let l = 1; l < win; l++) {
    const bpm = (60 * SR) / (HOP * l);
    if (bpm >= maxTempo) continue;
    const v = Math.log1p(1e6 * mean[l]) - 0.5 * ((Math.log2(bpm) - Math.log2(startBpm)) / stdBpm) ** 2;
    if (v > bestV) { bestV = v; best = l; }
  }
  return best > 0 ? (60 * SR) / (HOP * best) : 0;
}

// ---------------------------------------------------------------- beat tracker
/** librosa.beat.beat_track(onset_envelope, sr, hop, start_bpm=120, tightness=100, trim=True) -> frames */
export function beatTrack(env, { bpm = null, tightness = 100, trim = true } = {}) {
  const n = env.length;
  if (!env.some((v) => v !== 0)) return { bpm: 0, frames: [] };
  bpm = bpm || tempo(env);
  const fpb = Math.round(((SR / HOP) * 60) / bpm);
  // normalise by the (ddof=1) standard deviation
  let mu = 0; for (const v of env) mu += v; mu /= n;
  let sd = 0; for (const v of env) sd += (v - mu) ** 2; sd = Math.sqrt(sd / Math.max(n - 1, 1));
  const on = env.map((v) => v / (sd + 2.2250738585072014e-308));
  // local score: 'same' convolution with a Gaussian of +-fpb frames
  const K = 2 * fpb + 1, w = Float64Array.from({ length: K }, (_, i) => Math.exp(-0.5 * (((i - fpb) * 32) / fpb) ** 2));
  const local = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = 0; k < K; k++) { const j = i + fpb - k; if (j >= 0 && j < n) acc += w[k] * on[j]; }
    local[i] = acc;
  }
  // dynamic program
  const back = new Int32Array(n), cum = new Float64Array(n);
  let lmax = -Infinity; for (const v of local) if (v > lmax) lmax = v;
  const thresh = 0.01 * lmax, logFpb = Math.log(fpb);
  let first = true;
  for (let i = 0; i < n; i++) {
    let bestS = -Infinity, loc = -1;
    for (let l = i - Math.round(fpb / 2); l > i - 2 * fpb - 1; l--) {
      if (l < 0) break;
      const s = cum[l] - tightness * (Math.log(i - l) - logFpb) ** 2;
      if (s > bestS) { bestS = s; loc = l; }
    }
    cum[i] = loc >= 0 ? local[i] + bestS : local[i];
    if (first && local[i] < thresh) back[i] = -1;
    else { back[i] = loc; first = false; }
  }
  // last beat: last local maximum of cum above half the median of the local maxima
  const isMax = new Uint8Array(n);
  for (let i = 1; i < n - 1; i++) isMax[i] = cum[i] > cum[i - 1] && cum[i] >= cum[i + 1] ? 1 : 0;
  if (n > 1) isMax[n - 1] = cum[n - 1] > cum[n - 2] ? 1 : 0;
  const peaks = []; for (let i = 0; i < n; i++) if (isMax[i]) peaks.push(cum[i]);
  const th = peaks.length ? 0.5 * medianOf(peaks) : 0;
  let tail = n - 1;
  for (let i = n - 1; i >= 0; i--) if (isMax[i] && cum[i] >= th) { tail = i; break; }
  const beat = new Uint8Array(n);
  for (let i = tail; i >= 0; i = back[i]) beat[i] = 1;
  // trim weak leading / trailing beats (threshold: half the RMS of the Hann-smoothed beat scores)
  const bl = []; for (let i = 0; i < n; i++) if (beat[i]) bl.push(local[i]);
  let thr = 0;
  if (trim && bl.length) {
    const h = [0, 0.5, 1, 0.5, 0], L = Math.max(bl.length, 5), off = Math.floor((Math.min(bl.length, 5) - 1) / 2);
    // np.convolve(bl, h, 'same') (length max(len, 5))
    const full = new Float64Array(bl.length + 4);
    for (let i = 0; i < bl.length; i++) for (let k = 0; k < 5; k++) full[i + k] += bl[i] * h[k];
    const start = bl.length >= 5 ? 2 : off;
    let ss = 0; for (let i = 0; i < L; i++) ss += full[start + i] ** 2;
    thr = 0.5 * Math.sqrt(ss / L);
  }
  for (let i = 0; i < n && local[i] <= thr; i++) beat[i] = 0;
  for (let i = n - 1; i >= 0 && local[i] <= thr; i--) beat[i] = 0;
  const frames = []; for (let i = 0; i < n; i++) if (beat[i]) frames.push(i);
  return { bpm, frames };
}

function medianOf(a) {
  const s = Float64Array.from(a).sort(), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function percentile(a, q) {                       // numpy 'linear'
  const s = Float64Array.from(a).sort(), x = (q / 100) * (s.length - 1), i = Math.floor(x);
  return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (x - i) : s[i];
}

/**
 * vt/signals.music_beats: {tempo, times, strength (0..1.5), envT, env (normalised)} from mono
 * float samples at 22050 Hz. strength = max onset strength within +-50 ms / 98th percentile.
 */
export function musicBeats(y) {
  if (y.length < SR) return { tempo: 0, times: [], strength: [], envT: [], env: [] };
  const env = onsetStrength(y);
  const { bpm, frames } = beatTrack(env);
  const dt = HOP / SR, ref = percentile(env, 98) + 1e-9;
  const times = frames.map((f) => f * dt);
  const strength = times.map((b) => {
    let m = 0;
    const i0 = Math.max(0, Math.ceil((b - 0.05) / dt - 1e-9)), i1 = Math.min(env.length - 1, Math.floor((b + 0.05) / dt + 1e-9));
    for (let i = i0; i <= i1; i++) if (env[i] > m) m = env[i];
    return Math.min(Math.max(m / ref, 0), 1.5);
  });
  return { tempo: bpm, times, strength, envT: Array.from(env, (_, i) => i * dt), env: Array.from(env, (v) => v / ref) };
}

/**
 * Beat markers like vt/pipeline.beat_markers: score = strength x (0.4 + 0.6 min(energy, 1.2)) when a
 * dance-energy function is given (camera.beat_scores), ranked in [start, end] only;
 * tier 3 = top 10 %, 2 = top 25 %, 1 = top 55 %, 0 = rest.
 */
export function beatMarkers(beats, { start = 0, end = Infinity, energyAt = null } = {}) {
  const idx = []; beats.times.forEach((t, i) => { if (t >= start && t <= end) idx.push(i); });
  const scores = idx.map((i) => beats.strength[i] * (energyAt ? 0.4 + 0.6 * Math.min(energyAt(beats.times[i]), 1.2) : 1));
  const order = scores.map((s, k) => [s, k]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const rank = new Float64Array(scores.length);
  order.forEach(([, k], r) => (rank[k] = (r + 0.5) / Math.max(scores.length, 1)));
  return idx.map((i, k) => ({ t: beats.times[i], strength: beats.strength[i], score: scores[k], rank: rank[k],
    tier: rank[k] >= 0.9 ? 3 : rank[k] >= 0.75 ? 2 : rank[k] >= 0.45 ? 1 : 0 }));
}
