import { load } from "./engine.mjs";
import { readFileSync } from "node:fs";
const [, , lines = "../../bench/lines10.txt", threads = "4", model = "../../bench/models/doosha-avg13500-eq/onnx/model.onnx", ep = "cpu"] = process.argv;
const eng = await load({ model, data: "../data", threads: +threads, ep, extra: JSON.parse(process.env.OPTS || "{}") });
await eng.synth(eng.split("Warm up.")[0]);
const texts = readFileSync(lines, "utf8").split("\n").filter(Boolean);
let audio = 0, synth = 0, ph = 0, first = null; const c0 = process.cpuUsage(), w0 = performance.now();
for (const t of texts) {
  const a = performance.now(); const us = eng.split(t); const b = performance.now(); ph += b - a;
  for (const u of us) { const p = await eng.synth(u); audio += p.length / 24000; }
  const d = performance.now() - a; if (first === null) first = d; synth += d;
}
const wall = (performance.now() - w0) / 1000, c = process.cpuUsage(c0);
console.log(JSON.stringify({ threads: +threads, load_s: +(eng.loadMs / 1000).toFixed(2), first_audio_s: +(first / 1000).toFixed(3), x_realtime: +(audio / (synth / 1000)).toFixed(1),
  audio_s: +audio.toFixed(1), synth_s: +(synth / 1000).toFixed(1), phonemize_ms_total: +ph.toFixed(0), cores: +((c.user + c.system) / 1e6 / wall).toFixed(2), rss_peak_mb: Math.round(process.resourceUsage().maxRSS / 1024) }));
