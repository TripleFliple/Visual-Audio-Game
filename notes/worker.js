/* Listens for several notes at once with Spotify's Basic Pitch model.
   Keeps the last two seconds of sound, reads them again and again, and reports each note's start and end. */
importScripts('tf.min.js', 'tf-backend-wasm.min.js');
const SR = 22050, HOP = 256, N = 43844, FRAMES = 172, LOW = 21, KEYS = 88;
const START = 0.38, KEEP = 0.27, ONSET = 0.5, MIN = 0.08; // how sure the model must be, and the shortest note in seconds
const EDGE = 0.15;  // the model is unsure about the newest sound, so wait this long before trusting it
const SUB = 2.2;      // how much stronger the octave below must be to move a bass note down
let model = null, busy = false, id = 0, srcSr = 48000, slow = 0;
let ring, total, tEnd, done, on, struck, moved, lastRun, hist, phase;

function reset() {
  ring = new Float32Array(N * 2); total = 0; tEnd = 0; done = 0; lastRun = 0; phase = 0; hist = new Float32Array(0);
  moved = {}; struck = new Float32Array(KEYS); on = Array.from({ length: KEYS }, () => null);
}
reset();

/* 48 or 44.1 kHz down to 22.05 kHz, filtering out what would fold back as false tones */
let kern = null, HALF = 0;
const STEPS = 64;
function makeKernel() {
  const r = srcSr / SR, fc = 0.45 / r; HALF = Math.ceil(12 * r); kern = [];
  for (let s = 0; s <= STEPS; s++) {
    const k = new Float32Array(HALF * 2); let sum = 0;
    for (let i = 0; i < HALF * 2; i++) {
      const t = i - HALF + 1 - s / STEPS, w = 0.5 + 0.5 * Math.cos(Math.PI * Math.max(-1, Math.min(1, t / HALF)));
      k[i] = w * (t === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * t) / (Math.PI * t)); sum += k[i];
    }
    for (let i = 0; i < HALF * 2; i++) k[i] /= sum;
    kern.push(k);
  }
}
function push(x, end) {
  const r = srcSr / SR, a = new Float32Array(hist.length + x.length); a.set(hist); a.set(x, hist.length);
  let p = phase;
  for (; p + HALF + 1 < a.length; p += r) {
    const c = Math.floor(p), k = kern[Math.round((p - c) * STEPS)]; let s = 0;
    for (let i = 0; i < HALF * 2; i++) { const j = c - HALF + 1 + i; if (j >= 0) s += k[i] * a[j]; }
    ring[total % ring.length] = s; total++;
  }
  tEnd = end - (a.length - p) / srcSr; // time of the newest resampled sample
  const cut = Math.max(0, Math.floor(p) - HALF); hist = a.slice(cut); phase = p - cut;
}
const at = (i) => (i >= 0 && i < total && i >= total - ring.length ? ring[i % ring.length] : 0);
const timeOf = (frame) => tEnd - (total - frame * HOP) / SR;

function tone(s, n, midi) {
  let best = 0;
  for (const d of [-0.35, 0, 0.35]) {
    const w = 2 * Math.PI * 440 * Math.pow(2, (midi + d - 69) / 12) / SR; let a = 0, b = 0;
    for (let i = 0; i < n; i++) { const h = (0.5 - 0.5 * Math.cos(2 * Math.PI * i / n)) * at(s + i); a += h * Math.cos(w * i); b += h * Math.sin(w * i); }
    best = Math.max(best, Math.hypot(a, b));
  }
  return best;
}
/* A synth bass is nearly a pure tone, and the model tends to write it an octave too high */
function octave(midi, frame, until) {
  if (midi < 40 || midi > 62) return midi;
  const s = frame * HOP, n = Math.min(Math.floor(0.3 * SR), Math.max(Math.floor(0.14 * SR), (until - frame) * HOP));
  // lean towards the last answer for this note, so a repeated bass note doesn't flip between octaves
  const was = moved[midi], recent = was && frame - was.f < 2 * SR / HOP, need = recent ? (was.down ? SUB * 0.5 : SUB * 1.4) : SUB;
  const down = tone(s, n, midi - 12) > need * tone(s, n, midi);
  moved[midi] = { f: frame, down };
  return down ? midi - 12 : midi;
}

async function run() {
  if (busy || !model || total - lastRun < 0.12 * SR) return;
  busy = true; const mine = id, t0 = performance.now(), end = total; lastRun = end;
  const d = new Float32Array(N); for (let i = 0; i < N; i++) d[i] = at(end - N + i);
  const inp = tf.tensor3d(d, [1, N, 1]), out = model.execute(inp, ['Identity_1', 'Identity_2']);
  const [fr, os] = await Promise.all(out.map((o) => o.data()));
  inp.dispose(); out.forEach((o) => o.dispose());
  const ms = performance.now() - t0;
  if (mine === id) {
    const base = (end - N) / HOP, last = Math.floor((end - EDGE * SR) / HOP), msgs = [];
    for (let f = Math.max(done, Math.ceil(base)); f <= last; f++) {
      const q = Math.min(FRAMES - 1, Math.round(f - base)) * KEYS;
      let e = 0; for (let i = 0; i < HOP; i += 4) { const v = at(f * HOP + i); e += v * v; }
      const quiet = e / (HOP / 4) < 1e-6;
      for (let k = 0; k < KEYS; k++) {
        const p = quiet ? 0 : fr[q + k], hit = os[q + k]; let n = on[k];
        // the same note struck again
        if (n && hit > ONSET && struck[k] <= ONSET && f - n.f > 9) { stop(n, f - 2, msgs); n = on[k] = null; }
        if (!n && p > START) on[k] = n = { f, key: 0 };
        else if (n && p <= KEEP) { stop(n, f, msgs); on[k] = n = null; }
        if (n) {
          if (!n.key && (f - n.f) * HOP / SR >= MIN) { n.key = ++keys; msgs.push({ key: n.key, n: octave(k + LOW, n.f, f), t0: timeOf(n.f), t1: timeOf(f) }); }
        }
        struck[k] = hit;
      }
    }
    done = Math.max(done, last + 1);
    for (const n of on) if (n && n.key) msgs.push({ key: n.key, t1: timeOf(last) });
    postMessage({ type: 'notes', id: mine, upto: timeOf(last), notes: msgs, ms });
  }
  slow = slow ? slow * 0.8 + ms * 0.2 : ms;
  if (slow > 900) { postMessage({ type: 'slow' }); model = null; return; }
  setTimeout(() => { busy = false; run(); }, Math.min(250, ms * 0.6)); // leave a phone room to breathe
}
let keys = 0;
function stop(n, f, msgs) { if (n.key) msgs.push({ key: n.key, t1: timeOf(f), end: true }); }

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'listen') {
    id = m.id; srcSr = m.sr; reset(); makeKernel();
    m.port.onmessage = (ev) => { if (m.id === id) { push(ev.data.x, ev.data.end); run(); } };
  } else if (m.type === 'stop') { id = -1; reset(); }
};
(async () => {
  tf.wasm.setWasmPaths(new URL('.', location.href).href);
  tf.wasm.setThreadsCount(1);
  await tf.setBackend('wasm'); await tf.ready();
  const net = await tf.loadGraphModel('model/model.json');
  const w = net.execute(tf.zeros([1, N, 1]), ['Identity_1', 'Identity_2']); await w[0].data(); w.forEach((x) => x.dispose());
  model = net; postMessage({ type: 'ready' });
})().catch((err) => postMessage({ type: 'failed', why: String(err) }));
