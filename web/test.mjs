// Node test of the browser engine: node web/test.mjs -> speed, and web/dist/test.wav
import fs from 'node:fs';
const D = new URL('./dist/', import.meta.url);
let mem; const no = () => 0;
const wasi = new Proxy({}, { get: (_, k) => k === 'proc_exit' ? c => { throw Error('exit ' + c); } : no });
const { instance: { exports: e } } = await WebAssembly.instantiate(fs.readFileSync(new URL('doosha.wasm', D)), { wasi_snapshot_preview1: wasi });
e._initialize?.(); let t = performance.now();
const m = fs.readFileSync(new URL('../app/build/assets/model.bin', import.meta.url)), p = e.alloc(m.length); new Uint8Array(e.memory.buffer, p, m.length).set(m);
if (!e.load(p, m.length)) throw Error('load failed'); console.log('load', (performance.now() - t).toFixed(), 'ms, memory', e.memory.buffer.byteLength >> 20, 'MB');
const ids = fs.readFileSync(new URL('./test_ids.txt', import.meta.url), 'utf8').trim().split(' ').map(Number); new Int32Array(e.memory.buffer, e.ids(), ids.length).set(ids);
t = performance.now(); if (!e.start(ids.length, 3, 7)) throw Error('start'); const tp = performance.now() - t, ms = [], out = [];
for (;;) { t = performance.now(); const n = e.next(); ms.push(performance.now() - t); if (n < 0) throw Error('bad numbers'); if (!n) break; out.push(new Int16Array(e.memory.buffer, e.pcm(), n).slice()); }
ms.sort((a, b) => a - b); const n = out.reduce((a, x) => a + x.length, 0); console.log(`text ${ids.length} tokens ${tp.toFixed()} ms | ${(n / 48000).toFixed(1)} s | per 80 ms: median ${ms[ms.length >> 1].toFixed(1)} worst ${ms.at(-1).toFixed(1)} ms`);
const h = Buffer.alloc(44); h.write('RIFF'); h.writeUInt32LE(36 + 2 * n, 4); h.write('WAVEfmt ', 8); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(48000, 24); h.writeUInt32LE(96000, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(2 * n, 40);
fs.writeFileSync(new URL('./dist/test.wav', import.meta.url), Buffer.concat([h, ...out.map(x => Buffer.from(x.buffer))]));
