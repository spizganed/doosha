// Plain-file loader for the JS port of dizione (Apache-2.0, from tiny-voca): reads the same data files as Python dizione.
import { readFileSync } from "node:fs";
import { inflateRawSync } from "node:zlib";
import { join } from "node:path";
import { Phonemizer } from "./dizione/engine.js";
import { Model } from "./dizione/g2p.js";
import { unpackLexicon, gunzip } from "./dizione/lexicon.js";
import * as tables from "./dizione/tables.js";

// .npz = zip of .npy; read the central directory, handle stored and deflated entries, float32 only.
function readNpz(buf) {
  const out = {};
  let eocd = buf.length - 22;
  while (buf.readUInt32LE(eocd) !== 0x06054b50) eocd--;
  let at = buf.readUInt32LE(eocd + 16);
  const n = buf.readUInt16LE(eocd + 10);
  for (let i = 0; i < n; i++) {
    const method = buf.readUInt16LE(at + 10), csize = buf.readUInt32LE(at + 20);
    const nl = buf.readUInt16LE(at + 28), el = buf.readUInt16LE(at + 30), cl = buf.readUInt16LE(at + 32), off = buf.readUInt32LE(at + 42);
    const name = buf.toString("utf8", at + 46, at + 46 + nl).replace(/\.npy$/, "");
    const lh = off + 30 + buf.readUInt16LE(off + 26) + buf.readUInt16LE(off + 28);
    let raw = buf.subarray(lh, lh + csize);
    if (method === 8) raw = inflateRawSync(raw);
    const hl = raw.readUInt16LE(8), header = raw.toString("latin1", 10, 10 + hl);
    if (!header.includes("<f4")) throw new Error(`${name}: not float32`);
    const shape = (header.match(/\(([^)]*)\)/)[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number));
    const data = new Float32Array(raw.buffer.slice(raw.byteOffset + 10 + hl, raw.byteOffset + raw.length));
    out[name] = { shape, data };
    at += 46 + nl + el + cl;
  }
  return out;
}

export async function loadPhonemizer(dir) {
  const rd = (n) => readFileSync(join(dir, n));
  for (const n of ["abbreviations", "chat", "endings", "exceptions", "function_words", "homograph_fixes", "homograph_rules", "letters", "phrases", "units"]) tables.DATA[n + ".txt"] = rd(n + ".txt").toString("utf8");
  const lexicon = unpackLexicon(await gunzip(new Uint8Array(rd("lexicon.packed.gz"))));
  const weights = readNpz(rd("g2p.npz"));
  const model = new Model(JSON.parse(rd("g2p.json")), (name) => weights[name]);
  return new Phonemizer({ lexicon, align: JSON.parse(rd("align.json")), model, homographs: JSON.parse(rd("homographs.json")) });
}
