// AcousticBench core — in-browser port of the Python harness.
// No dependencies. Deterministic seeded synth + classical baselines + metrics.
export const RATE = 16000;

// ---------- seeded RNG ----------
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------- synth ----------
export function makeTone(kind, rng, rate = RATE, seconds = 2.4) {
  const n = Math.floor(rate * seconds);
  const out = new Float32Array(n);
  if (kind === "tone") {
    const freqs = [220, 440, 660, 880, 1320];
    const f = freqs[Math.floor(rng() * freqs.length)];
    for (let i = 0; i < n; i++) out[i] = 0.6 * Math.sin(2 * Math.PI * f * i / rate);
  } else if (kind === "noise") {
    for (let i = 0; i < n; i++) out[i] = randn(rng) * 0.25;
  } else if (kind === "chirp") {
    let a = 150 + rng() * 450, b = 1800 + rng() * 3200;
    if (rng() < 0.5) { const t = a; a = b; b = t; }
    for (let i = 0; i < n; i++) {
      const t = i / rate;
      const phase = 2 * Math.PI * (a * t + (b - a) * t * t / (2 * seconds));
      out[i] = 0.6 * Math.sin(phase);
    }
  }
  return out;
}
export function roughen(sig, rng) {
  const out = new Float32Array(sig.length);
  const g = 0.35 + rng() * 0.5;
  let prev = 0;
  for (let i = 0; i < sig.length; i++) {
    const dirty = sig[i] * g + randn(rng) * 0.16;
    const v = i === 0 ? dirty : 0.92 * prev + 0.08 * dirty;
    out[i] = Math.max(-1, Math.min(1, v));
    prev = out[i];
  }
  return out;
}
export function synthRIR(durationS, rate, t60, distanceM, seed) {
  const rng = mulberry32(seed);
  const n = Math.max(1, Math.floor(durationS * rate));
  const tau = Math.max(t60 / 6.9078, 1e-3);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    out[i] = randn(rng) * Math.exp(-t / tau);
  }
  const peakAt = Math.min(n - 1, Math.floor(distanceM / 343 * rate));
  out[peakAt] += 3.0;
  let m = 1e-9;
  for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(out[i]));
  for (let i = 0; i < n; i++) out[i] = out[i] / m * 0.9;
  return out;
}
export function makeEventClip(doubleKnock, rng, rate = RATE) {
  const n = Math.floor(rate * 3.0);
  const sig = new Float32Array(n);
  for (let i = 0; i < n; i++) sig[i] = randn(rng) * 0.02;
  const knocks = doubleKnock ? 2 : 1;
  const spans = [];
  for (let k = 0; k < knocks; k++) {
    const at = 0.4 + k * 1.1 + (rng() - 0.5) * 0.1;
    const s0 = Math.floor(at * rate);
    const s1 = Math.min(n, Math.floor((at + 0.2) * rate));
    for (let i = s0; i < s1; i++) {
      const j = i - s0;
      sig[i] += Math.sin(2 * Math.PI * 180 * j / rate) * Math.exp(-j / (rate * 0.03)) * 0.8;
    }
    spans.push({ label: "knock", onset_s: s0 / rate, offset_s: s1 / rate });
  }
  return { sig, spans };
}

// ---------- fast radix-2 FFT (512) ----------
const HANN512 = (() => { const w = new Float64Array(512); for (let i = 0; i < 512; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / 511)); return w; })();
const REV512 = (() => { const r = new Uint16Array(512); for (let i = 0; i < 512; i++) { let x = i, y = 0; for (let b = 0; b < 9; b++) { y = (y << 1) | (x & 1); x >>= 1; } r[i] = y; } return r; })();
function magSpectrum(frame) {
  const N = 512;
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) re[REV512[i]] = (frame[i] || 0) * HANN512[i];
  for (let len = 2; len <= N; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let c = 1, s = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j];
        const vr = re[i + j + len / 2] * c - im[i + j + len / 2] * s;
        const vi = re[i + j + len / 2] * s + im[i + j + len / 2] * c;
        re[i + j] = ur + vr; im[i + j] = ui + vi;
        re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
        const nc = c * wr - s * wi, ns = c * wi + s * wr;
        c = nc; s = ns;
      }
    }
  }
  const mags = new Float64Array(N / 2 + 1);
  for (let k = 0; k <= N / 2; k++) mags[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
  return mags;
}

export function spectralFeats(sig, rate) {
  const n = sig.length;
  let rms = 0;
  for (let i = 0; i < n; i++) rms += sig[i] * sig[i];
  rms = Math.sqrt(rms / Math.max(1, n));
  const frame = 512, hop = 1024;
  const mags = [];
  const nFrames = Math.max(1, Math.floor(n / hop));
  const step = Math.max(1, Math.floor(nFrames / 24));
  for (let fi = 0; fi * hop < n && mags.length < 24; fi += step) {
    const s = fi * hop;
    const f = new Float64Array(frame);
    for (let i = 0; i < frame; i++) f[i] = sig[s + i] || 0;
    mags.push(magSpectrum(f));
  }
  if (!mags.length) {
    const f = new Float64Array(frame);
    for (let i = 0; i < Math.min(frame, n); i++) f[i] = sig[i];
    mags.push(magSpectrum(f));
  }
  const freqs = [];
  for (let k = 0; k <= 256; k++) freqs.push(k * rate / 512);
  const flats = [], cents = [];
  for (const r of mags) {
    let g = 0, m = 0;
    for (let k = 0; k < r.length; k++) { g += Math.log(r[k] + 1e-12); m += r[k] + 1e-12; }
    g = Math.exp(g / r.length); m = m / r.length;
    flats.push(g / Math.max(m, 1e-12));
    let num = 0, den = 0;
    for (let k = 0; k < r.length; k++) { num += freqs[k] * r[k]; den += r[k]; }
    cents.push(num / Math.max(den, 1e-12));
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
  // linear slope of centroid over time
  const times = cents.map((_, i) => i * hop / rate);
  let slope = 0;
  if (cents.length > 1) {
    const mx = mean(times), my = mean(cents);
    let num = 0, den = 0;
    for (let i = 0; i < times.length; i++) { num += (times[i] - mx) * (cents[i] - my); den += (times[i] - mx) ** 2; }
    slope = den > 0 ? num / den : 0;
  }
  return { rms, flatness: mean(flats), centroid_hz: mean(cents), drift_hz_s: slope };
}
export function decideKind(f) {
  if (f.rms < 1e-6 || f.flatness >= 0.22) return "noise";
  if (Math.abs(f.drift_hz_s) >= 320) return "chirp";
  return "tone";
}

// ---------- baselines ----------
export function inferSpectralToy(sig, rate) {
  const f = spectralFeats(sig, rate);
  const tag = decideKind(f);
  const raw = {
    noise: (f.flatness - 0.22) * 8,
    chirp: Math.abs(f.drift_hz_s) / 320 - 1,
    tone: 1 - f.flatness * 4
  };
  raw[tag] = (raw[tag] || 0) + 2;
  const keys = Object.keys(raw);
  const mx = Math.max(...keys.map(k => raw[k]));
  const ex = keys.map(k => Math.exp(raw[k] - mx));
  const s = ex.reduce((a, b) => a + b, 0);
  const conf = {};
  keys.forEach((k, i) => conf[k] = ex[i] / s);
  return { tag, confidences: conf };
}
export function decayT60(sig, rate, topDb = -6, bottomDb = -32) {
  const x = Array.from(sig);
  if (x.length < rate / 10) throw new Error("Clip too short for a T60 fit.");
  let peak = 0, pv = -1;
  for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); if (a > pv) { pv = a; peak = i; } }
  const tail = x.slice(peak);
  // Schroeder backward integration
  const e = new Float64Array(tail.length);
  let acc = 0;
  for (let i = tail.length - 1; i >= 0; i--) { acc += tail[i] * tail[i]; e[i] = acc; }
  if (e[0] <= 0) throw new Error("Impulse has no energy.");
  const curve = Array.from(e, v => 10 * Math.log10(v / e[0] + 1e-12));
  const times = curve.map((_, i) => i / rate);
  let sel = curve.map((c, i) => (c <= topDb && c >= bottomDb) ? i : -1).filter(i => i >= 0);
  if (sel.length < 8) sel = curve.map((c, i) => (c <= -6 && c >= -28) ? i : -1).filter(i => i >= 0);
  if (sel.length < 5) throw new Error("Decay curve too short for a line fit.");
  const xs = sel.map(i => times[i]), ys = sel.map(i => curve[i]);
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length, my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0, den = 0;
  for (let i = 0; i < xs.length; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  const slope = den > 0 ? num / den : 0;
  if (slope >= -1e-6) throw new Error("Decay slope is not negative.");
  return -60 / slope;
}
export function inferRoomRule(sig, rate) {
  const t = decayT60(sig, rate);
  const tag = t < 0.54 ? "office" : (t < 0.84 ? "meeting" : "lecture");
  return { tag, t60: t };
}
export function arrivalRange(sig, rate, ratio = 0.05) {
  let peak = 0;
  for (const v of sig) peak = Math.max(peak, Math.abs(v));
  if (peak <= 0) throw new Error("Silent clip.");
  for (let i = 0; i < sig.length; i++) {
    if (Math.abs(sig[i]) >= ratio * peak) return i / rate * 343;
  }
  return sig.length / rate * 343;
}
export function detectSpans(sig, rate, floorDb = -26, mergeS = 0.15, minS = 0.10) {
  const win = Math.max(1, Math.floor(rate / 100));
  const n = Math.ceil(sig.length / win);
  const rms = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < win; j++) { const v = sig[i * win + j] || 0; s += v * v; }
    rms[i] = Math.sqrt(s / win + 1e-12);
  }
  let peak = 0;
  for (const v of rms) peak = Math.max(peak, v);
  if (peak <= 0) return [];
  const thresh = peak * Math.pow(10, floorDb / 20);
  const spans = [];
  let i = 0;
  while (i < n) {
    if (rms[i] < thresh) { i++; continue; }
    let j = i;
    while (j < n && rms[j] >= thresh) j++;
    spans.push([i * win / rate, Math.min(j * win / rate, sig.length / rate)]);
    i = j;
  }
  const merged = [];
  for (const [a, b] of spans) {
    if (merged.length && a - merged[merged.length - 1][1] <= mergeS) merged[merged.length - 1][1] = b;
    else merged.push([a, b]);
  }
  return merged.filter(([a, b]) => b - a >= minS);
}

// ---------- metrics ----------
function latencyStats(ms) {
  const v = ms.filter(x => x != null);
  if (!v.length) return { mean: null, p50: null, p95: null };
  const s = [...v].sort((a, b) => a - b);
  const q = p => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  return { mean: v.reduce((a, b) => a + b, 0) / v.length, p50: q(0.5), p95: q(0.95) };
}
export function classifyMetrics(truth, pred, confs, lat) {
  const cats = [...new Set([...truth, ...pred])].sort();
  const pos = Object.fromEntries(cats.map((c, i) => [c, i]));
  const grid = cats.map(() => cats.map(() => 0));
  truth.forEach((t, i) => { grid[pos[t]][pos[pred[i]]]++; });
  const per = {}, f1s = [], ps = [], rs = [];
  let wsum = 0, sup = 0;
  cats.forEach(c => {
    const i = pos[c];
    const tp = grid[i][i];
    const supC = grid[i].reduce((a, b) => a + b, 0);
    const outC = grid.reduce((a, row) => a + row[i], 0);
    const prec = outC ? tp / outC : 0, rec = supC ? tp / supC : 0;
    const f1 = (prec + rec === 0) ? 0 : 2 * prec * rec / (prec + rec);
    per[c] = { precision: prec, recall: rec, f1, support: supC };
    ps.push(prec); rs.push(rec); f1s.push(f1); wsum += f1 * supC; sup += supC;
  });
  const hits = grid.reduce((s, row, i) => s + row[i], 0);
  const total = grid.flat().reduce((a, b) => a + b, 0);
  const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
  const L = latencyStats(lat || []);
  // ECE
  let ece = null, nEce = 0;
  const pairs = (confs || []).map((c, i) => [c, truth[i] === pred[i]]).filter(([c]) => c != null && c >= 0 && c <= 1);
  if (pairs.length) {
    nEce = pairs.length; ece = 0;
    for (let b = 0; b < 10; b++) {
      const lo = b / 10, hi = (b + 1) / 10;
      const sel = pairs.filter(([c]) => b === 9 ? (c >= lo && c <= hi) : (c >= lo && c < hi));
      if (sel.length) {
        const acc = sel.filter(([, ok]) => ok).length / sel.length;
        const avg = sel.reduce((s, [c]) => s + c, 0) / sel.length;
        ece += sel.length / pairs.length * Math.abs(acc - avg);
      }
    }
  }
  return {
    task: "classification", n_evaluated: total, n_correct: hits,
    accuracy: total ? hits / total : 0,
    macro_precision: mean(ps), macro_recall: mean(rs), macro_f1: mean(f1s),
    weighted_f1: sup ? wsum / sup : 0, labels: cats, per_class: per,
    mean_latency_ms: L.mean, p50_latency_ms: L.p50, p95_latency_ms: L.p95,
    ece, ece_count: nEce
  };
}
export function regressMetrics(truth, pred, lat, groups, task = "t60") {
  const err = pred.map((p, i) => p - truth[i]);
  const ae = err.map(Math.abs);
  const mean = a => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
  const s = [...ae].sort((a, b) => a - b);
  const by = {};
  if (groups) {
    const bucket = {};
    groups.forEach((g, i) => { if (g) (bucket[g] = bucket[g] || []).push(i); });
    for (const g of Object.keys(bucket).sort()) {
      const idx = bucket[g];
      const e = idx.map(i => err[i]);
      by[g] = { n: idx.length, mae: mean(e.map(Math.abs)), rmse: Math.sqrt(mean(e.map(v => v * v))) };
    }
  }
  const ssRes = err.reduce((a, v) => a + v * v, 0);
  const m = mean(truth);
  const ssTot = truth.reduce((a, v) => a + (v - m) ** 2, 0);
  const L = latencyStats(lat || []);
  return {
    task, n_evaluated: truth.length,
    mae: mean(ae), rmse: Math.sqrt(mean(err.map(v => v * v))),
    median_ae: s.length ? s[Math.floor(s.length / 2)] : 0,
    r2: ssTot > 0 ? 1 - ssRes / ssTot : null,
    mean_latency_ms: L.mean, p50_latency_ms: L.p50, p95_latency_ms: L.p95,
    by_condition: by
  };
}
export function detectMetrics(truthSpans, predSpans, tol = 0.22, lat = []) {
  let tp = 0, fp = 0, fn = 0;
  const perClip = [];
  truthSpans.forEach((t, ci) => {
    const p = predSpans[ci] || [];
    const used = new Array(t.length).fill(false);
    let hit = 0;
    for (const [pon] of p) {
      let best = null, bi = -1;
      t.forEach(([ton], i) => {
        if (used[i]) return;
        const g = Math.abs(pon - ton);
        if (g <= tol && (best == null || g < best)) { best = g; bi = i; }
      });
      if (bi >= 0) { used[bi] = true; hit++; }
    }
    tp += hit; fp += p.length - hit; fn += t.length - hit;
    const d = 2 * hit + (p.length - hit) + (t.length - hit);
    perClip.push(d ? 2 * hit / d : 1);
  });
  const prec = (tp + fp) ? tp / (tp + fp) : 0;
  const rec = (tp + fn) ? tp / (tp + fn) : 0;
  const L = latencyStats(lat);
  return {
    task: "events", n_evaluated: truthSpans.length,
    n_true_events: tp + fn, n_pred_events: tp + fp,
    precision: prec, recall: rec,
    event_f1: (prec + rec === 0) ? 0 : 2 * prec * rec / (prec + rec),
    mean_clip_f1: perClip.length ? perClip.reduce((a, b) => a + b, 0) / perClip.length : 0,
    mean_latency_ms: L.mean, p50_latency_ms: L.p50, p95_latency_ms: L.p95,
    tolerance_s: tol
  };
}

// ---------- datasets (generated on demand, cached) ----------
const cache = new Map();
export function getClips(datasetId) {
  if (cache.has(datasetId)) return cache.get(datasetId);
  let clips = [];
  if (datasetId === "demo-clean" || datasetId === "demo-messy") {
    const messy = datasetId === "demo-messy";
    const rng = mulberry32(messy ? 20261124 : 20261123);
    ["tone", "noise", "chirp"].forEach(kind => {
      for (let i = 0; i < 10; i++) {
        let sig = makeTone(kind, rng);
        if (messy) sig = roughen(sig, rng);
        clips.push({ id: `${kind}_${String(i).padStart(2, "0")}`, tag: kind, sig, group: kind });
      }
    });
  } else if (datasetId === "demo-events") {
    const rng = mulberry32(20261222);
    for (let i = 0; i < 12; i++) {
      const dbl = i % 2 === 0;
      const { sig, spans } = makeEventClip(dbl, rng);
      clips.push({ id: `clip_${String(i).padStart(2, "0")}`, tag: dbl ? "double" : "single", sig, spans, group: dbl ? "double" : "single" });
    }
  } else if (datasetId === "synth-rooms-dev") {
    const plan = [
      { room: "office", t60: 0.32, dims: [3.4, 3.1, 2.5] }, { room: "office", t60: 0.40, dims: [4.4, 3.2, 2.6] },
      { room: "office", t60: 0.47, dims: [5.2, 3.6, 2.7] }, { room: "meeting", t60: 0.58, dims: [5.8, 4.0, 2.9] },
      { room: "meeting", t60: 0.68, dims: [6.2, 5.2, 3.0] }, { room: "meeting", t60: 0.78, dims: [7.4, 5.6, 3.1] },
      { room: "lecture", t60: 0.95, dims: [8.4, 6.2, 3.3] }, { room: "lecture", t60: 1.10, dims: [10.4, 7.2, 3.6] },
      { room: "lecture", t60: 1.25, dims: [11.6, 8.4, 4.1] }
    ];
    const mics = [[0.58, 0.46, 0.42], [0.66, 0.60, 0.58], [0.44, 0.72, 0.62], [0.72, 0.38, 0.52]];
    const src = [0.28, 0.34, 0.46];
    let idx = 0;
    plan.forEach((p, pi) => {
      const at = (d, f) => [d[0] * f[0], d[1] * f[1], d[2] * f[2]];
      const s = at(p.dims, src);
      mics.forEach((mf, mi) => {
        const mpos = at(p.dims, mf);
        const dist = Math.hypot(mpos[0] - s[0], mpos[1] - s[1], mpos[2] - s[2]);
        const sig = synthRIR(3.0, RATE, p.t60, dist, 20261123 + pi * 17 + (mi + 1));
        clips.push({ id: `room-${pi}-${mi}`, tag: p.room, sig, t60: p.t60, distance: dist, group: p.room });
        idx++;
      });
    });
  }
  cache.set(datasetId, clips);
  return clips;
}

export const DATASETS = [
  { id: "demo-clean", name: "Demo clean sounds", domain: "simulated", blurb: "Clean tones, noise and chirps." },
  { id: "demo-messy", name: "Demo degraded stand-in", domain: "real", blurb: "Same generators with noise + low-pass. Stand-in for real." },
  { id: "demo-events", name: "Demo sound-event clips", domain: "simulated", blurb: "One / two-knock clips with onset labels." },
  { id: "synth-rooms-dev", name: "Synthetic shoebox RIRs", domain: "simulated", blurb: "Shoebox RIRs with Sabine T60 + distance labels." }
];
export const MODELS = [
  { id: "spectral-toy", name: "Spectral toy rules", task: "classes", blurb: "Flatness + centroid drift for tones / noise / chirps." },
  { id: "fixed-tag", name: "Fixed-tag baseline", task: "classes", blurb: "Always predicts one tag." },
  { id: "schroeder-t60", name: "Schroeder decay T60", task: "t60", blurb: "Classical T60 from backward integration." },
  { id: "decay-room-rule", name: "Decay room rule", task: "room", blurb: "T60 bands → office / meeting / lecture." },
  { id: "onset-range", name: "Onset range baseline", task: "distance", blurb: "First arrival × 343 m/s." },
  { id: "energy-events", name: "Energy event detector", task: "events", blurb: "Adaptive energy gate for knocks." }
];

export function runModel(modelId, sig, rate, opts = {}) {
  const t0 = performance.now();
  let out;
  if (modelId === "spectral-toy") { const r = inferSpectralToy(sig, rate); out = { tag: r.tag, number: null, conf: r.confidences[r.tag], events: [] }; }
  else if (modelId === "fixed-tag") { const tag = opts.tag || "noise"; out = { tag, number: null, conf: 1, events: [] }; }
  else if (modelId === "schroeder-t60") { const v = decayT60(sig, rate); out = { tag: String(v), number: v, conf: null, events: [] }; }
  else if (modelId === "decay-room-rule") { const r = inferRoomRule(sig, rate); out = { tag: r.tag, number: null, conf: null, events: [] }; }
  else if (modelId === "onset-range") { const v = arrivalRange(sig, rate); out = { tag: String(v), number: v, conf: null, events: [] }; }
  else if (modelId === "energy-events") {
    const spans = detectSpans(sig, rate);
    out = { tag: spans.length ? "knock" : "silence", number: null, conf: null, events: spans.map(([a, b]) => ({ label: "knock", onset_s: a, offset_s: b })) };
  } else throw new Error("Unknown model " + modelId);
  out.ms = performance.now() - t0;
  return out;
}

export function scoreRun(modelId, datasetId, opts = {}) {
  const clips = getClips(datasetId);
  const model = MODELS.find(m => m.id === modelId);
  if (!model) throw new Error("Unknown model.");
  const task = model.task;
  const tagsT = [], tagsP = [], confs = [], lats = [], groups = [];
  const numsT = [], numsP = [];
  const evT = [], evP = [];
  const itemScores = [];
  let errors = 0;
  for (const c of clips) {
    try {
      const r = runModel(modelId, c.sig, RATE, opts);
      lats.push(r.ms);
      if (task === "t60") {
        numsT.push(c.t60); numsP.push(r.number); groups.push(c.group);
        itemScores.push(-Math.abs(r.number - c.t60));
      } else if (task === "distance") {
        numsT.push(c.distance); numsP.push(r.number); groups.push(c.group);
        itemScores.push(-Math.abs(r.number - c.distance));
      } else if (task === "events") {
        const want = (c.spans || []).map(s => [s.onset_s, s.offset_s]);
        const got = (r.events || []).map(e => [e.onset_s, e.offset_s]);
        evT.push(want); evP.push(got);
        // clip f1
        const used = new Array(want.length).fill(false);
        let hit = 0;
        for (const [pon] of got) {
          for (let i = 0; i < want.length; i++) {
            if (!used[i] && Math.abs(pon - want[i][0]) <= 0.22) { used[i] = true; hit++; break; }
          }
        }
        const d = want.length + got.length;
        itemScores.push(d ? 2 * hit / d : 1);
        tagsT.push(c.tag); tagsP.push(r.tag); confs.push(r.conf);
      } else if (task === "room") {
        tagsT.push(c.tag); tagsP.push(r.tag); confs.push(r.conf); groups.push(c.group);
        itemScores.push(r.tag === c.tag ? 1 : 0);
      } else {
        tagsT.push(c.tag); tagsP.push(r.tag); confs.push(r.conf); groups.push(c.group);
        itemScores.push(r.tag === c.tag ? 1 : 0);
      }
    } catch (e) { errors++; }
  }
  let summary;
  if (task === "t60" || task === "distance") summary = regressMetrics(numsT, numsP, lats, groups, task);
  else if (task === "events") summary = detectMetrics(evT, evP, 0.22, lats);
  else { summary = classifyMetrics(tagsT, tagsP, confs, lats); summary.task = task; }
  summary.n_items = clips.length;
  summary.n_errors = errors;
  summary.item_scores = itemScores;
  summary.model_info = { id: modelId };
  summary.isolation = "direct";
  const warns = [];
  if (errors) warns.push(`${errors} clip(s) failed to score.`);
  if ((task === "room" || task === "classes") && confs.every(c => c == null)) warns.push("No confidences, so calibration (ECE) is unavailable.");
  summary.warnings = warns;
  return summary;
}

export function compareRuns(simSummary, realSummary) {
  const task = simSummary.task || realSummary.task || "room";
  const rows = task === "t60" || task === "distance"
    ? [["mae", "Mean absolute error"], ["rmse", "Root mean squared error"], ["median_ae", "Median absolute error"], ["mean_latency_ms", "Mean latency (ms)"]]
    : task === "events"
      ? [["event_f1", "Event F1"], ["precision", "Event precision"], ["recall", "Event recall"], ["mean_latency_ms", "Mean latency (ms)"]]
      : [["accuracy", "Accuracy"], ["macro_f1", "Macro F1"], ["macro_precision", "Macro precision"], ["macro_recall", "Macro recall"], ["weighted_f1", "Weighted F1"], ["ece", "Calibration error"], ["mean_latency_ms", "Mean latency (ms)"]];
  return rows.map(([key, label]) => {
    const a = simSummary[key], b = realSummary[key];
    const gap = (typeof a === "number" && typeof b === "number") ? b - a : null;
    return { key, label, simulated: a, real: b, gap };
  });
}
