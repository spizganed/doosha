#!/usr/bin/env node
// Doosha TTS server: JSON lines on stdin, framed binary on stdout. See ../README.md for the protocol.
//   in : {"op":"speak","id":"a1","text":"...","speed":1.0}  {"op":"cancel","id":"a1"}  {"op":"quit"}
//   out: frames  [u8 kind][u32le length][payload]   kind 1 = PCM: u32le request seq + s16le mono 24 kHz samples
//                                                    kind 2 = event: UTF-8 JSON
import { load, chunks } from "./engine.mjs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i > 0 ? process.argv[i + 1] : d; };
const model = arg("model", join(here, "../model/model.onnx"));
const data = arg("data", join(here, "../data"));
const threads = +arg("threads", 3);

const frame = (kind, payload) => { const h = Buffer.alloc(5); h[0] = kind; h.writeUInt32LE(payload.length, 1); process.stdout.write(h); process.stdout.write(payload); };
const event = (o) => frame(2, Buffer.from(JSON.stringify(o)));

const eng = await load({ model, data, threads });
await eng.synth(eng.split("Warm up.")[0]);
event({ ev: "ready", sampleRate: 24000, loadMs: Math.round(eng.loadMs) });

const queue = []; const cancelled = new Set(); let seq = 0, busy = false, current = null;
async function pump() {
  if (busy) return; busy = true;
  while (queue.length) {
    const job = queue.shift(); current = job.id; const t0 = performance.now(), n = ++seq;
    if (cancelled.delete(job.id)) { event({ ev: "cancelled", id: job.id }); continue; }
    let parts;
    try { parts = chunks(eng, job.text); } catch (e) { event({ ev: "error", id: job.id, message: String(e.message || e) }); continue; }
    event({ ev: "start", id: job.id, seq: n, chunks: parts.length });
    let ok = true;
    for (let i = 0; i < parts.length; i++) {
      if (cancelled.has(job.id)) { cancelled.delete(job.id); event({ ev: "cancelled", id: job.id }); ok = false; break; }
      try {
        const pcm = await eng.synth(parts[i], { speed: job.speed });
        const head = Buffer.alloc(4); head.writeUInt32LE(n);
        frame(1, Buffer.concat([head, Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength)]));
        event({ ev: "chunk", id: job.id, seq: n, i, samples: pcm.length, ms: Math.round(performance.now() - t0) });
      } catch (e) { event({ ev: "error", id: job.id, message: String(e.message || e) }); ok = false; break; }
    }
    current = null;
    if (ok) event({ ev: "done", id: job.id, seq: n, ms: Math.round(performance.now() - t0) });
  }
  busy = false;
}
// readline runs on the event loop while session.run works in a thread, so a cancel arrives between chunks.
createInterface({ input: process.stdin }).on("line", (line) => {
  let m; try { m = JSON.parse(line); } catch { return event({ ev: "error", message: "bad json" }); }
  if (m.op === "speak") { queue.push({ id: m.id, text: String(m.text || ""), speed: m.speed ?? 1 }); pump(); }
  else if (m.op === "cancel") { const k = queue.findIndex((j) => j.id === m.id); if (k >= 0) { queue.splice(k, 1); event({ ev: "cancelled", id: m.id }); } else if (current === m.id) cancelled.add(m.id); }
  else if (m.op === "quit") process.exit(0);
}).on("close", () => process.exit(0));
