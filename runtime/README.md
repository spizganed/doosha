# Doosha runtime without Python

Node prototype: JS dizione (from tiny-voca, Apache-2.0) + onnxruntime-node. Same ONNX file, same tokens as Python.

- `node/doosha-tts.mjs`: server. JSON lines on stdin, framed binary on stdout.
- `node/engine.mjs`: `load()`, `synth()`, `chunks()` (short first chunk). Import it to run in-process.
- `node/phonemizer.mjs`: loads the dizione data files (no GGUF). `node/dizione/`, `node/text.js`: copied from `ext/tiny-voca/js`.
- `data/`: dizione tables, `lexicon.packed.gz` (made by `node/pack-lexicon.mjs`), `g2p.npz`, `model.json`.
- `model/model.onnx`: link to the model (not in git).
- `rust/`: ORT-only speed test with the `ort` crate (no phonemizer).
- `node/bench.mjs`, `node/client-test.mjs`: speed test and protocol test.

Run: `cd node && npm i && node client-test.mjs`.

## Protocol

stdin, one JSON per line:
- `{"op":"speak","id":"a1","text":"...","speed":1.0}`: queued, one at a time.
- `{"op":"cancel","id":"a1"}`: drops a queued job or stops the running one after its current chunk (at most 1 s).
- `{"op":"quit"}`.

stdout, frames `[u8 kind][u32le length][payload]`:
- kind 1, PCM: payload = `u32le seq` + s16le mono 24 kHz samples (one chunk).
- kind 2, event: UTF-8 JSON: `ready {sampleRate,loadMs}`, `start {id,seq,chunks}`, `chunk {id,seq,i,samples,ms}`, `done {id,seq,ms}`, `cancelled {id}`, `error {id,message}`.

stderr: logs only.
