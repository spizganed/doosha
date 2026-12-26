<p align="center">
  <img src="assets/social-preview.png" width="760" alt="Doosha — 48 kHz Neural TTS in Pure C & WebAssembly">
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/spizganed/doosha"><b>Try on Hugging Face Spaces</b></a>
  · <a href="https://spizganed.github.io/doosha/">GitHub Pages Demo</a>
  · <a href="https://huggingface.co/spizganed/doosha">HF Weights</a>
  · <a href="RECIPE.md">Training Recipe</a>
  · <a href="LESSONS.md">Engineering Log & Lessons</a>
  · <a href="c/doosha.h">C API</a>
</p>

> **Why "Doosha"?** From Polish ***dusza*** ("soul") and its diminutive ***duszek*** ("little ghost"), spelled the way English reads it (*doo-sha*)—represented by our little pink ghost mascot.
>
> **The goal:** build the best-sounding, most human 48 kHz voice possible that stays light enough to run **anywhere**—on a phone, a Raspberry Pi, a laptop, or inside a browser tab—with **no cloud server, no Python/ONNX bloat, and no 6 GB desktop GPU.**

---

## How Doosha Compares

| Engine | Sample Rate | Size | Runtime / Deps | Runs in Browser / Phone CPU? | Voice Cloning |
|---|---:|---:|---|---|---|
| **Doosha** | **48 kHz** | **~79 MB** | **Pure C (zero deps)** | **Yes (3–5× RT, 84 KB WASM)** | **Yes (zero-shot)** |
| Piper / VITS | 22 kHz | ~60 MB | ONNX Runtime + espeak | CPU only (synthetic/flat) | No |
| Kokoro-82M | 24 kHz | 85–330 MB | ONNX / PyTorch + espeak (GPL) | Heavy in browser | No |
| Upstream Pocket TTS | 24 kHz | ~100 MB | Python + PyTorch | Python only | Yes |
| XTTS / Chatterbox / Orpheus | 24 kHz | 2–16 GB | PyTorch + CUDA GPU | Needs desktop/cloud GPU | Yes |

*Honest trade-off:* Doosha currently ships **one default voice (`p307`) and one language (English)**, while multi-gigabyte GPU models still win on dramatic acting/laughs and 20+ languages. Because the entire model is a **single `<100 MB` (~79 MB) swappable file** (plus tiny runtime `.voice` files for zero-shot cloning), you can drop in new voices, upgraded decoders, or future languages later without changing the engine.

---

## Highlights

- **48 kHz studio-rate output** — custom 18.5M-param streaming ConvNeXt + iSTFT decoder (`Decoder48`) paired with Kyutai's 18M Pocket TTS FlowLM (1-step drifting head).
- **Zero runtime dependencies** — pure C (`libc` + `libm`), no Python, no PyTorch, no ONNX Runtime.
- **Any CPU architecture** — native ARM64 NEON (`<arm_neon.h>`), WebAssembly SIMD (`<wasm_simd128.h>`), and portable 128-bit vector C (`c/doosha_simd.h`) that auto-vectorizes to SSE/AVX/RVV/scalar.
- **Streaming & low latency** — 80 ms frame streaming (audio starts playing after the first ~1–2 frames, before the sentence finishes generating).
- **Single-file swappable weights (`<100 MB`)** — `model.bin` (~79 MB, mixed fp16/fp32) + `tokens.txt` (98 KB). Ships English with one default voice (`p307`) today; swap in custom `.voice` files or newer model binaries anytime.

## Real-World Speed (Measured on an Android ARM64 Phone)

All timings below are measured directly on a single phone (no GPU, no server):

| Target | Cold Load | Time to First Sound | Speed (per 80 ms frame) | Real-Time Factor |
|---|---:|---:|---:|---:|
| **Android App (native ARM64 NEON, fp16)** | ~0.5 s | **91–151 ms** | ~15 ms | **~5× real-time** |
| **Portable C CLI (ARM64 NEON)** | ~0.5 s | ~100 ms | ~18 ms | **~4.5× real-time** (`3.8 s` audio in `1.79 s` incl. load) |
| **Portable C CLI (generic SIMD, 1 core)** | ~0.5 s | ~140 ms | ~35 ms | **~2.3× real-time** (`3.8 s` audio in `3.21 s` incl. load) |
| **Browser (WebAssembly SIMD, 1 thread)** | ~0.4–1.1 s | **~50–150 ms** | **~22 ms** (median) | **~2.8–3.6× real-time** (~369 MB WASM RAM) |

---

## Quickstart: C Library & CLI

### Build the CLI
```bash
# Portable build (x86_64, RISC-V, Linux, macOS, MinGW/Clang on Windows)
cc -O3 -ffast-math -Ic c/doosha.c c/doosha_cli.c -lm -o doosha

# Native ARM64 NEON + fp16 + pthreads (Android / Apple Silicon / Linux ARM64)
cc -O3 -ffast-math -march=armv8.2-a+fp16+fp16fml+dotprod -Ic c/doosha.c c/doosha_cli.c -lm -lpthread -o doosha
```

### Run it
```bash
./doosha model.bin tokens.txt out.wav "Build failed. Check the linker error first, then try again."
```

### Embed in C / C++ / Rust / Go / Swift / Zig / Python
Only 5 functions in [`c/doosha.h`](c/doosha.h):

```c
#include "doosha.h"

static int on_audio(const int16_t *pcm, int num_samples, void *userdata) {
    // 48 kHz mono int16 PCM, streamed in 80 ms (3840-sample) chunks
    return 0; // return non-zero to stop early
}

int main(void) {
    Doosha *d = doosha_open("model.bin", "tokens.txt");
    doosha_say(d, "Hello from literally any CPU.", 0, on_audio, NULL);
    doosha_close(d);
}
```

You can also load directly from memory buffers with `doosha_open_mem(...)` and clear cross-sentence context with `doosha_reset(d)`.

### OpenAI-Compatible Local Server (Pure C, Zero Deps)
Drop-in local `/v1/audio/speech` endpoint for Open WebUI, Home Assistant, SillyTavern, or scripts:

```bash
cc -O3 -ffast-math -Ic c/doosha.c c/doosha_serve.c -lm -lpthread -o doosha-serve
./doosha-serve model.bin tokens.txt 8000

curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from local Doosha."}' \
  -o out.wav
```

### Clone Your Own Voice (Zero Training)
Swap the voice prompt inside any Doosha `model.bin` using 5–20 s of reference audio:

```bash
python tools/make_voice.py --base model.bin --out my_voice.bin --voice ref.wav
./doosha my_voice.bin tokens.txt out.wav "Now speaking in my own 48 kHz voice."
```

---

## Browser Demo (`web/`)

Live demo: **https://spizganed.github.io/doosha/**

- Compiles the exact same C engine to `doosha.wasm` (84 KB) with `clang --target=wasm32-wasi -O3 -msimd128`.
- Streams 48 kHz PCM from a Web Worker (`web/worker.js`) into a real-time `AudioWorkletProcessor` (`web/worklet.js`).
- Runs 100% locally in the browser—nothing is sent to any server.

Build locally:
```bash
bash web/build.sh
node web/test.mjs            # Node benchmark + web/dist/test.wav
python3 -m http.server 8080 --directory web/dist
```

---

## Android App & System TTS (`app/`)

- Zero-Gradle Android build (`app/build.sh` invokes `javac`, `d8`, `aapt2`, `clang` directly).
- Includes rich English text normalization (`Chat.java`, `Numbers.java`, `Text.java`, `res/raw/units.txt`) for numbers, units, currencies, code/paths, URLs, and chat slang.
- Registers `DooshaTtsService` (`android.speech.tts.TextToSpeechService`), so any Android app or screen reader can select **Doosha** as the system TTS engine.

```bash
bash app/build.sh
adb install -r app/build/doosha.apk
```

---

## Repository Layout

```text
c/          Portable C library (doosha.h, doosha.c, doosha_simd.h), CLI & OpenAI HTTP server
tools/      Custom voice cloning script (make_voice.py)
app/        Android demo app, system TTS service, native C engine, export.py
web/        WebAssembly SIMD build, Web Worker, AudioWorklet, static demo page
model/      PyTorch 48 kHz Decoder48 architecture, GAN trainer, and evaluator
colab/      Colab GPU training scripts (pretraining, fine-tuning, FlowLM LoRA)
data/       Holdout lists and dataset metadata
assets/     Project icon (SVG & PNG) and social preview banner
RECIPE.md   Full training, curation, and export recipe
```

---

## Credits & Licenses

- **Code:** Apache 2.0 (see [`LICENSE`](LICENSE)).
- **Voice weights (`model.bin`):** CC-BY 4.0.
- Built on [**Kyutai Pocket TTS**](https://github.com/kyutai-labs/pocket-tts) (18M English FlowLM + Mimi latent space) and trained on the [**VCTK Corpus**](https://datashare.ed.ac.uk/handle/10283/3443) (speaker `p307`, CC-BY 4.0).
