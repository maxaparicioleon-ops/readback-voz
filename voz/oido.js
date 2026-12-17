// Reconocedor de voz local. Modelo: stt_en_conformer_ctc_small, de NVIDIA NeMo (CC BY 4.0), convertido por k2-fsa/sherpa-onnx.
// Recibe {x: Float32Array a 16 kHz, cuts: [[inicio, fin], ...] en segundos} y devuelve palabras con tiempos.
import * as ort from './ort.mjs';

// Los pesos van como texto base64 en tres partes, porque la página solo sirve tipos de archivo conocidos.
const PARTS = ['modelo-0.txt', 'modelo-1.txt', 'modelo-2.txt'], BYTES = 46419854, PART = 15600000, SIZE = 61893140 + 12361745;
let ready;

async function bytes(name, add) {
  const r = await fetch(new URL(name, import.meta.url));
  if (!r.ok) throw new Error(name + ' ' + r.status);
  const rd = r.body.getReader(), out = [];
  for (;;) { const { done, value } = await rd.read(); if (done) break; out.push(value); add(value.length); }
  return out;
}
const B64 = new Uint8Array(128); [...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => { B64[c.charCodeAt(0)] = i; });
async function weights(name, out, p, add) {
  const r = await fetch(new URL(name, import.meta.url)); if (!r.ok) throw new Error(name + ' ' + r.status);
  const rd = r.body.getReader(), end = Math.min(BYTES, p + PART); let acc = 0, n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; for (const c of value) { if (c === 61) continue; acc = acc << 6 | B64[c]; if (++n === 4) { if (p < end) out[p++] = acc >> 16; if (p < end) out[p++] = acc >> 8; if (p < end) out[p++] = acc; acc = n = 0; } } add(value.length); }
  if (n === 3) { out[p++] = acc >> 10; out[p++] = acc >> 2; } else if (n === 2) out[p++] = acc >> 4;
  if (p !== end) throw new Error(name + ' incompleto');
}
const join = a => { const o = new Uint8Array(a.reduce((s, c) => s + c.length, 0)); let p = 0; for (const c of a) { o.set(c, p); p += c.length; } return o; };

function load() {
  return ready ||= (async () => {
    let got = 0; const add = n => { got += n; postMessage({ load: Math.min(1, got / SIZE) }); };
    const model = new Uint8Array(BYTES);
    const [w, t] = await Promise.all([bytes('ort.wasm', add), fetch(new URL('tokens.json', import.meta.url)).then(r => r.json()), ...PARTS.map((p, i) => weights(p, model, i * PART, add))]);
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = join(w).buffer;
    const s = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    return { s, t };
  })().catch(e => { ready = null; throw e; });
}

// espectrograma mel como lo calcula NeMo
const N = 512, HOP = 160, MEL = 80;
const win = new Float32Array(N); for (let i = 0; i < 400; i++) win[56 + i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 399);
const cosT = new Float32Array(N / 2), sinT = new Float32Array(N / 2); for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos(2 * Math.PI * i / N); sinT[i] = -Math.sin(2 * Math.PI * i / N); }
const toHz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27);
const top = 15 + 27 * Math.log(8) / Math.log(6.4), pts = Array.from({ length: MEL + 2 }, (_, i) => toHz(top * i / (MEL + 1)));
const bank = Array.from({ length: MEL }, (_, m) => { const [l, c, r] = pts.slice(m, m + 3), o = []; for (let k = 0; k <= N / 2; k++) { const f = k * 16000 / N, v = Math.min((f - l) / (c - l), (r - f) / (r - c)); if (v > 0) o.push([k, v * 2 / (r - l)]); } return o; });
function fft(re, im) {
  for (let i = 1, j = 0; i < N; i++) { let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; } }
  for (let l = 2; l <= N; l <<= 1) { const h = l >> 1, q = N / l; for (let i = 0; i < N; i += l) for (let k = 0; k < h; k++) { const c = cosT[k * q], s = sinT[k * q], a = i + k, b = a + h, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
}
function feats(x) {
  const T = Math.floor(x.length / HOP) + 1, out = new Float32Array(MEL * T), y = new Float32Array(x.length + N);
  y[N / 2] = x[0]; for (let i = 1; i < x.length; i++) y[N / 2 + i] = x[i] - 0.97 * x[i - 1];
  const re = new Float32Array(N), im = new Float32Array(N);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < N; i++) re[i] = (y[t * HOP + i] || 0) * win[i]; im.fill(0); fft(re, im);
    for (let m = 0; m < MEL; m++) { let e = 0; for (const [k, v] of bank[m]) e += v * (re[k] * re[k] + im[k] * im[k]); out[m * T + t] = Math.log(e + 2 ** -24); }
  }
  for (let m = 0; m < MEL; m++) { let s = 0, q = 0; for (let t = 0; t < T; t++) s += out[m * T + t]; s /= T; for (let t = 0; t < T; t++) q += (out[m * T + t] - s) ** 2; q = Math.sqrt(q / Math.max(1, T - 1)) + 1e-5; for (let t = 0; t < T; t++) out[m * T + t] = (out[m * T + t] - s) / q; }
  return { out, T };
}

// Compara el audio contra la frase que se debía decir. Para cada palabra devuelve cuánto le faltó
// a esa palabra para ser lo que mejor explica el sonido (0 = se dijo tal cual).
let dict;
function align(t, lp, goal) {
  dict ||= new Map(t.map((w, i) => [w, i]));
  const V = lp.dims[2], F = lp.dims[1], d = lp.data, BL = V - 1, starts = []; let s = '';
  for (const w of goal) { starts.push(s.length); s += '\u2581' + w.replace(/ /g, '\u2581'); }
  const n = s.length, arcs = [], into = Array.from({ length: n + 1 }, () => []), edge = new Set([0, n, ...starts]);
  for (let p = 0; p < n; p++) for (let l = 1; l <= 14 && p + l <= n; l++) { const k = dict.get(s.slice(p, p + l)); if (k != null) { into[p + l].push(arcs.length); arcs.push([p, p + l, k]); } }
  const A = arcs.length, S = A + 2 * (n + 1), bp = new Int32Array(F * S).fill(-1), best = new Float32Array(F); let cur = new Float32Array(S).fill(-1e9), prev;
  if (F * S > 4e6) return null;
  for (let f = 0; f < F; f++) { let b = -1e9; for (let k = 0; k < V; k++) if (d[f * V + k] > b) b = d[f * V + k]; best[f] = b; }
  for (let f = 0; f < F; f++) {
    prev = cur; cur = new Float32Array(S).fill(-1e9); const o = f * V;
    const ends = new Float32Array(n + 1).fill(-1e9), endA = new Int32Array(n + 1).fill(-1);
    if (f) for (let p = 1; p <= n; p++) for (const a of into[p]) if (prev[a] > ends[p]) { ends[p] = prev[a]; endA[p] = a; }
    for (let p = 0; p <= n; p++) {
      const B = A + p, G = A + n + 1 + p; let v = f ? prev[B] : p ? -1e9 : 0, from = f ? B : -1; if (ends[p] > v) { v = ends[p]; from = endA[p]; } if (f && prev[G] > v) { v = prev[G]; from = G; }
      cur[B] = v + d[o + BL]; bp[f * S + B] = from;
      if (edge.has(p)) { let g = f ? prev[G] : -1e9, gf = G; const e = (f ? Math.max(prev[B], ends[p]) : p ? -1e9 : 0) - 5; if (e > g) { g = e; gf = f ? (prev[B] >= ends[p] ? B : endA[p]) : -1; } cur[G] = g + best[f] - 0.15; bp[f * S + G] = gf; }
    }
    for (let a = 0; a < A; a++) {
      const [p, , k] = arcs[a]; let v = f ? prev[a] : -1e9, from = a; const B = A + p, G = A + n + 1 + p;
      if (f ? prev[B] > v : !p) { v = f ? prev[B] : 0; from = f ? B : -1; } if (f && prev[G] > v) { v = prev[G]; from = G; }
      if (f && ends[p] > v) { if (arcs[endA[p]][2] !== k) { v = ends[p]; from = endA[p]; } else for (const b of into[p]) if (arcs[b][2] !== k && prev[b] > v) { v = prev[b]; from = b; } }
      cur[a] = v + d[o + k]; bp[f * S + a] = from;
    }
  }
  let q = A + n, v = cur[q]; if (cur[A + n + 1 + n] > v) { v = cur[A + n + 1 + n]; q = A + n + 1 + n; } for (const a of into[n]) if (cur[a] > v) { v = cur[a]; q = a; }
  if (v < -1e8) return null;
  const st = new Int32Array(F); for (let f = F - 1; f >= 0; f--) { st[f] = q; q = bp[f * S + q]; }
  const out = goal.map(() => ({ d: 0, n: 0, a: -1, b: -1 })), wi = p => { let i = starts.length - 1; while (i && starts[i] > p) i--; return i; };
  let pend = 0;
  for (let f = 0; f < F; f++) {
    const c = st[f]; if (c >= A + n + 1) { pend = 0; continue; }
    const gap = best[f] - d[f * V + (c < A ? arcs[c][2] : BL)];
    if (c < A) { const w = out[wi(arcs[c][0])]; w.d += gap + pend; pend = 0; if (w.a < 0) w.a = f * .04; w.b = f * .04 + .04; w.n++; } else pend += gap;
  }
  if (pend) out.at(-1).d += pend;
  return out;
}

async function hear({ s, t }, x, t0, goal, keep) {
  const { out, T } = feats(x), r = await s.run({ audio_signal: new ort.Tensor('float32', out, [1, MEL, T]), length: new ort.Tensor('int64', BigInt64Array.of(BigInt(T)), [1]) });
  const lp = r[s.outputNames[0]]; if (goal) keep.al = align(t, lp, goal); const V = lp.dims[2], F = lp.dims[1], d = lp.data, words = []; let prev = V - 1;
  for (let f = 0; f < F; f++) {
    let b = 0, v = -1e9; for (let k = 0; k < V; k++) if (d[f * V + k] > v) { v = d[f * V + k]; b = k; }
    if (b !== V - 1) {
      const at = t0 + f * 0.04;
      if (b !== prev) { const p = t[b]; if (p.startsWith('\u2581') || !words.length) words.push({ w: p.replace('\u2581', ''), a: at, b: at + 0.04, p: v }); else { const w = words.at(-1); w.w += p; w.b = at + 0.04; w.p = Math.min(w.p, v); } }
      else words.at(-1).b = at + 0.04;
    }
    prev = b;
  }
  return words.filter(w => w.w && w.w !== '<unk>');
}

onmessage = async ({ data }) => {
  try {
    const m = await load(); if (!data.x) return;
    const words = [], keep = {}; let i = 0;
    for (const [a, b] of data.cuts) { postMessage({ id: data.id, part: i++ / data.cuts.length }); words.push(...await hear(m, data.x.subarray(Math.floor(a * 16000), Math.floor(b * 16000)), a, data.goal, keep)); }
    postMessage({ id: data.id, words, al: keep.al || null });
  } catch (e) { postMessage({ id: data.id, error: String(e?.message || e) }); }
};
