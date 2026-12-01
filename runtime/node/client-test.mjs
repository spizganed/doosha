// Test client: spawns the server, speaks texts, measures time to first PCM frame and RTF, checks cancel. Writes WAV to --out.
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { wav } from "./text.js";
const texts = { one: "Hello there, this is a short test of the new voice.", three: "The quarterly revenue rose 17.3% to $4.82 billion, beating analyst estimates, and the shares jumped in late trading. Dr. Nguyen called at 9:45 a.m. on Thursday. Please read the report before the meeting starts." };
const p = spawn("node", [new URL("doosha-tts.mjs", import.meta.url).pathname, ...process.argv.slice(2)], { stdio: ["pipe", "pipe", "inherit"] });
let buf = Buffer.alloc(0); const waiters = []; const log = [];
p.stdout.on("data", (d) => { buf = Buffer.concat([buf, d]); for (;;) { if (buf.length < 5) break; const len = buf.readUInt32LE(1); if (buf.length < 5 + len) break; const kind = buf[0], pl = buf.subarray(5, 5 + len); buf = buf.subarray(5 + len);
  const m = kind === 2 ? JSON.parse(pl) : { ev: "pcm", samples: (len - 4) / 2, pcm: Buffer.from(pl.subarray(4)), t: performance.now() }; log.push(m); waiters.splice(0).forEach((w) => w()); } });
const until = (f) => new Promise((res) => { const c = () => (log.some(f) ? res() : waiters.push(c)); c(); });
const send = (o) => p.stdin.write(JSON.stringify(o) + "\n");
await until((m) => m.ev === "ready"); console.log("ready", log.find((m) => m.ev === "ready"));
for (const [k, text] of Object.entries(texts)) {
  log.length = 0; const t0 = performance.now(); send({ op: "speak", id: k, text }); await until((m) => m.ev === "done" && m.id === k);
  const pcm = log.filter((m) => m.ev === "pcm"), total = pcm.reduce((s, m) => s + m.samples, 0) / 24000, end = performance.now() - t0;
  console.log(k, JSON.stringify({ first_audio_ms: Math.round(pcm[0].t - t0), chunks: pcm.length, audio_s: +total.toFixed(2), total_ms: Math.round(end), x_realtime: +(total / (end / 1000)).toFixed(1) }));
  writeFileSync(`/tmp/claude-0/-root-projects-mtty-mtty/76a8cd7f-4fa3-491c-add0-29e7ec9ded8a/scratchpad/${k}.wav`, Buffer.from(wav(Float32Array.from(new Int16Array(Buffer.concat(pcm.map((m) => m.pcm)).buffer.slice(0)), (x) => x / 32768), 24000)));
}
log.length = 0; const t1 = performance.now(); send({ op: "speak", id: "c", text: texts.three }); await until((m) => m.ev === "pcm"); send({ op: "cancel", id: "c" });
await until((m) => m.ev === "cancelled" || m.ev === "done"); console.log("cancel", log.filter((m) => m.ev !== "pcm").map((m) => m.ev).join(","), "ms", Math.round(performance.now() - t1));
send({ op: "quit" });
