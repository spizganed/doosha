// Doosha engine for Node: JS dizione + onnxruntime-node. One object, sentence by sentence.
import * as ort from "onnxruntime-node";
import { readFileSync } from "node:fs";
import { loadPhonemizer } from "./phonemizer.mjs";
import { utterancesOf, sentences, finished } from "./text.js";

export async function load({ model, data, threads = 4, ep = "cpu", graphOpt = "all", extra = {} }) {
  const t0 = performance.now();
  const config = JSON.parse(readFileSync(data + "/model.json", "utf8"));
  const [phonemizer, session] = await Promise.all([
    loadPhonemizer(data),
    ort.InferenceSession.create(model, { executionProviders: [ep], intraOpNumThreads: threads, interOpNumThreads: 1, graphOptimizationLevel: graphOpt, ...extra }),
  ]);
  const one = (v) => new ort.Tensor("float32", Float32Array.of(v), [1]);
  const big = (a) => new ort.Tensor("int64", BigInt64Array.from(a, BigInt), [1, a.length]);
  return {
    config, phonemizer, session, loadMs: performance.now() - t0,
    split: (text) => utterancesOf(text, phonemizer, config.max_tokens - 12),
    async synth({ ids, stress }, { speed = 1, pitchShift = 0, pitchRange = 1 } = {}) {
      const out = await session.run({
        tokens: big(ids), stress: big(stress), voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),
        speed: one(speed), pitch_shift: one(pitchShift), pitch_range: one(pitchRange),
      });
      const a = out.audio.data; // Float32Array, 24 kHz
      let top = 0; for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
      const g = top > 0.99 ? 0.99 / top : 1;
      const pcm = new Int16Array(a.length);
      for (let i = 0; i < a.length; i++) pcm[i] = Math.max(-32768, Math.min(32767, Math.round(a[i] * g * 32767)));
      return pcm;
    },
  };
}

// Chunks of a text, first chunk short: a long first sentence is cut at its first clause mark, so the first audio is ready
// after about a ninth of the shorter part. Later sentences are made while the first plays (9x real time), so they stay whole.
export function chunks(eng, text, { firstMaxTokens = 40, minWords = 4 } = {}) {
  const sents = sentences(finished(text));
  const out = [];
  sents.forEach((s, i) => {
    const whole = eng.split(s);
    const cut = i === 0 && whole.length === 1 && whole[0].ids.length > firstMaxTokens ? /^(.*?[,;:—])\s+(.+)$/s.exec(s) : null;
    if (cut && cut[1].split(" ").length >= minWords) out.push(...eng.split(cut[1]), ...eng.split(cut[2]));
    else out.push(...whole);
  });
  return out;
}
