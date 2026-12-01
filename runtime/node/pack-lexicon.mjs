// Build step (Node only): lexicon.tsv -> lexicon.packed.gz, the form the JS dizione reads fast.
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { packLexicon } from "./dizione/lexicon.js";
const [src, out] = process.argv.slice(2);
const entries = readFileSync(src, "utf8").split("\n").filter(Boolean).map((l) => { const c = l.indexOf("\t"); return [l.slice(0, c), l.slice(c + 1)]; });
writeFileSync(out, gzipSync(packLexicon(entries), { level: 9 }));
