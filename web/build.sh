#!/bin/bash
# Build the browser demo into web/dist/: WASM engine, TeaVM text rules, UI, and assets.
# Needs clang, lld, wasi-libc, libclang-rt-*-dev-wasm32, javac, java, and ../local/teavm/*.jar.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
mkdir -p dist

# 1. C engine -> web/dist/doosha.wasm (no relaxed SIMD: it produces broken audio)
F="--target=wasm32-wasi -O3 -ffast-math -msimd128 -mexec-model=reactor -I. -Wno-unused-value -Wl,--export-memory,--initial-memory=16777216,--max-memory=1073741824,-z,stack-size=1048576,-s"
clang $F -o dist/doosha.wasm engine.c -lm

# 2. Java text rules + tokenizer -> web/dist/text.js via TeaVM
WORK="${TMPDIR:-/tmp}/doosha-teavm"
rm -rf "$WORK" && mkdir -p "$WORK/src/com/spizganed/doosha" "$WORK/cls"
for f in Chat Numbers Text Tokens; do
  sed -e 's/\\p{N}/\\p{Nd}/g' \
      -e 's/\\\\x{1F000}-\\\\x{1FAFF}\\\\x{FE0F}\\\\x{200D}\\\\x{20E3}/\\\\uFE0F\\\\u200D\\\\u20E3/g' \
      -e 's/\\\\R/(?:\\\\r\\\\n|[\\\\r\\\\n])/g' \
      "$ROOT/app/java/com/spizganed/doosha/$f.java" > "$WORK/src/com/spizganed/doosha/$f.java"
done
cp java/com/spizganed/doosha/Norm.java java/com/spizganed/doosha/Web.java "$WORK/src/com/spizganed/doosha/"
CP=$(printf '%s:' "$ROOT"/local/teavm/*.jar)
javac -cp "${CP%:}" -d "$WORK/cls" "$WORK/src/com/spizganed/doosha/"*.java
java -Xmx512m -cp "${CP%:}" org.teavm.cli.TeaVMRunner \
  -t js -d dist -f text.js --js-module-type es2015 -m \
  -p "$WORK/cls" "$ROOT"/local/teavm/*.jar -- com.spizganed.doosha.Web

# 3. Copy web UI + app assets into web/dist/
cp index.html worker.js worklet.js dist/
cp "$ROOT/app/build/assets/tokens.txt" "$ROOT/app/res/raw/units.txt" "$ROOT/app/res/raw/presets.txt" "$ROOT/app/res/drawable/icon.png" "$ROOT/assets/icon.svg" dist/
ln -sf "$ROOT/app/build/assets/model.bin" dist/model.bin
ls -lh dist/
