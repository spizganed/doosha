#!/bin/bash
# Build the browser demo into web/dist/: WASM engine, native JS text rules, UI, and assets.
# Needs clang, lld, wasi-libc, and libclang-rt-*-dev-wasm32.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
mkdir -p dist

# 1. C engine -> web/dist/doosha.wasm (no relaxed SIMD: it produces broken audio)
F="--target=wasm32-wasi -O3 -ffast-math -msimd128 -mexec-model=reactor -I. -Wno-unused-value -Wl,--export-memory,--initial-memory=16777216,--max-memory=1073741824,-z,stack-size=1048576,-s"
clang $F -o dist/doosha.wasm engine.c -lm

# 2. Copy web UI, native JS text rules, and app assets into web/dist/
cp index.html worker.js worklet.js text.js dist/
cp "$ROOT/app/build/assets/tokens.txt" "$ROOT/app/res/raw/units.txt" "$ROOT/app/res/raw/presets.txt" "$ROOT/app/res/drawable/icon.png" "$ROOT/assets/icon.svg" dist/
ln -sf "$ROOT/app/build/assets/model.bin" dist/model.bin
ls -lh dist/
