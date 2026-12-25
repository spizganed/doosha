// Doosha browser worker: loads WASM engine + native JS text rules, streams 48 kHz int16 PCM chunks.
import * as text from './text.js?v=4';

let eng = null;
let stopId = -1;

async function fetchProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out;
}

async function init() {
  const t0 = performance.now();
  const [wasmBuf, pieces, units] = await Promise.all([
    fetch('./doosha.wasm?v=5').then(r => { if (!r.ok) throw new Error('wasm fetch failed'); return r.arrayBuffer(); }),
    fetch('./tokens.txt?v=3').then(r => { if (!r.ok) throw new Error('tokens fetch failed'); return r.text(); }),
    fetch('./units.txt?v=3').then(r => { if (!r.ok) throw new Error('units fetch failed'); return r.text(); }),
  ]);

  const no = () => 0;
  const wasi = new Proxy({}, {
    get: (_, k) => k === 'proc_exit' ? c => { throw new Error('exit ' + c); } : no,
  });
  const { instance: { exports: e } } = await WebAssembly.instantiate(wasmBuf, { wasi_snapshot_preview1: wasi });
  e._initialize?.();

  text.init(pieces, units);
  text.sentences('Hi 1.');

  let lastPost = 0;
  const model = await fetchProgress('./model.bin', (loaded, total) => {
    const now = performance.now();
    if (now - lastPost > 120 || (total && loaded >= total)) {
      lastPost = now;
      postMessage({ type: 'progress', loaded, total });
    }
  });

  postMessage({ type: 'status', text: 'Loading weights…' });
  const p = e.alloc(model.length);
  if (!p) throw new Error('out of memory');
  new Uint8Array(e.memory.buffer, p, model.length).set(model);
  if (!e.load(p, model.length)) throw new Error('model load failed');

  eng = e;
  postMessage({
    type: 'ready',
    loadMs: Math.round(performance.now() - t0),
    memMB: e.memory.buffer.byteLength >> 20,
  });
}

async function speak(id, raw, seed) {
  if (!eng) { postMessage({ type: 'error', id, message: 'engine not ready' }); return; }
  const parts = text.sentences(raw);
  if (!parts.length) { postMessage({ type: 'done', id, samples: 0, genMs: 0, firstMs: 0 }); return; }

  const tStart = performance.now();
  let firstMs = 0;
  let totalSamples = 0;
  let frames = 0;
  let synthMs = 0;
  eng.reset();

  for (let si = 0; si < parts.length; si++) {
    if (stopId === id) return;
    const s = parts[si];
    const ids = text.encode(s);
    if (!ids.length) continue;
    if (si > 0) {
      const gap = new Int16Array(11520); // 240 ms inter-sentence pause
      totalSamples += gap.length;
      postMessage({ type: 'chunk', id, pcm: gap, firstMs, samples: totalSamples, synthMs: Math.round(synthMs), frames }, [gap.buffer]);
    }
    new Int32Array(eng.memory.buffer, eng.ids(), ids.length).set(ids);
    const tail = s.split(' ').length <= 4 ? 3 : 2;
    const tp0 = performance.now();
    if (!eng.start(ids.length, tail, (seed + si) | 0)) {
      postMessage({ type: 'error', id, message: 'sentence too long for buffer' });
      return;
    }
    synthMs += performance.now() - tp0;

    for (;;) {
      if (stopId === id) return;
      const tf0 = performance.now();
      const n = eng.next();
      const df = performance.now() - tf0;
      if (n < 0) { postMessage({ type: 'error', id, message: 'engine error' }); return; }
      if (!n) break;
      synthMs += df;
      frames++;
      if (!firstMs) firstMs = Math.round(performance.now() - tStart);
      totalSamples += n;
      const pcm = new Int16Array(eng.memory.buffer, eng.pcm(), n).slice();
      postMessage({ type: 'chunk', id, pcm, firstMs, samples: totalSamples, synthMs: Math.round(synthMs), frames }, [pcm.buffer]);
      await new Promise(r => setTimeout(r, 0));
    }
  }

  if (stopId === id) return;
  postMessage({ type: 'done', id, samples: totalSamples, genMs: Math.round(synthMs), firstMs, frames });
}

async function loadVoice(buf, name) {
  if (!eng) { postMessage({ type: 'error', message: 'engine not ready' }); return; }
  const bytes = new Uint8Array(buf);
  const ptr = eng.alloc(bytes.length);
  new Uint8Array(eng.memory.buffer, ptr, bytes.length).set(bytes);
  if (!eng.set_voice(ptr, bytes.length)) {
    postMessage({ type: 'error', message: `invalid .voice file (${name})` });
    return;
  }
  postMessage({ type: 'voice_loaded', name });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init();
    else if (data.type === 'speak') await speak(data.id, data.text, data.seed ?? (Date.now() & 0x7fffffff));
    else if (data.type === 'stop') stopId = data.id;
    else if (data.type === 'voice') await loadVoice(data.buf, data.name || 'custom.voice');
  } catch (err) {
    postMessage({ type: 'error', id: data.id, message: err?.message || String(err) });
  }
};
