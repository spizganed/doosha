# Doosha Engineering Log — Mistakes, Bugs & Breakthroughs

A single-file field guide of what actually worked, what failed, and how every jump in quality and speed was found while building Doosha (a ~79 MB, 48 kHz, zero-dependency pure-C & WebAssembly neural TTS engine).

## Legend

| Tag | Meaning |
|---|---|
| **[WIN]** | Verified improvement (kept in production `model.bin` / engine) |
| **[DROP]** | Tested and rejected (hurt audio, metrics, or complexity) |
| **[BUG]** | Real failure caught by ear, CTC, or profiling — and its root-cause fix |
| **[INSIGHT]** | Core finding about the model, losses, or audio physics |

---

## 0. Evolution Across Generations (v1 -> v4)

*Name origin:* Polish ***dusza*** ("soul") and its diminutive ***duszek*** ("little ghost"), spelled **Doosha** the way English reads it (*doo-sha*).

- **v1–v2 — Synthetic-Teacher Student + HiFTNet (34.6 MB ONNX, archived):**
  - **[INSIGHT]** Distilled a small acoustic student + HiFTNet vocoder from 36,236 Qwen3-TTS VoiceDesign clips (`joint-noise-avg-13500`, 7.5–9.8× RT on phone via ONNX Runtime, NISQA 4.10 vs 4.59 teacher).
  - **[DROP]** Hit a hard naturalness ceiling: synthetic teacher artifacts baked in, loud `tʃ`/`dʒ` stops (+2–3 dB), +10 dB noise floor next to speech, 0.5–0.7 s first-audio latency, and heavy ONNX Runtime + phonemizer dependencies.
- **v3 — Pocket TTS + 24 kHz Mimi (Rust/ONNX champion, `blend50`):**
  - **[WIN]** Switching to Kyutai Pocket TTS's continuous-latent FlowLM dramatically boosted naturalness (47/50 read eval, Distill-MOS 4.33) and enabled zero-shot voice prompting.
  - **[DROP]** Still capped at 24 kHz (Mimi sounded muffled compared to studio audio) and required an ~800 MB ONNX Runtime bundle.
- **v4 (Current) — 18M FlowLM + Custom 48 kHz `Decoder48` in Pure C & WebAssembly (~79 MB):**
  - **[WIN]** Trained a custom 18.5M causal streaming 48 kHz vocoder (`Decoder48`) directly on real studio VCTK audio (`p307`), replaced ONNX Runtime + Python + phonemizer with zero-dependency pure C (`c/doosha.c`, 84 KB `doosha.wasm`), cut first-audio latency to **50–150 ms**, and added Android system TTS + pure-C OpenAI `/v1/audio/speech` server.

---

## 1. 48 kHz Streaming Vocoder (`Decoder48`)

- **[WIN] Custom 18.5M 48 kHz streaming vocoder over 24 kHz Mimi:**
  - Replacing Pocket TTS's 24 kHz Mimi decoder with a causal hierarchical ConvNeXt + overlap-add iSTFT vocoder (`model/decoder48.py`) jumped blind listening scores from **`1/10` (Mimi 24 kHz)** to **`8–10/10` (48 kHz)** on the exact same FlowLM latents.
- **[WIN] Longer crops (`--seg 32`) + higher speaker share (`90% p307`) + `--buzz 1.0` only (`ft_v6_pure`):**
  - Moving from 3k steps / `seg 16` (1.28 s) / 70-30 mix (`ft_v6_bph`) to 6k steps / `seg 32` (2.56 s) / 90-10 mix / `--buzz 1.0` only (`ft_v6_pure`) lifted held-out `p307` **PESQ `2.50 -> 2.61`**, `breathy` PESQ **`2.53 -> 2.60`**, `mel 0.4373 -> 0.4248`, and beat heavier smoothing (`ft_v6_bph_long`) head-to-head in blind listening (`6.83` vs `6.50`, two `10/10`s).
- **[INSIGHT] Over-sanitizing kills warmth:**
  - Stacking extra `pump` + `harm` losses at `seg 16` improved objective artifact metrics (`buzz100`, 10 ms hop dip) but stripped micro-texture and vocal warmth, making the voice feel "like a generic TTS on top of the teacher." Removing `pump`/`harm` at `seg 32` restored human warmth *and* scored better on PESQ and `buzz100` (`+1.5 dB` vs `+1.7 dB`).
- **[DROP] `v7` Latent Transformer (`ctxformer`, 2 layers over 12.5 Hz latents):**
  - Built to improve long-range prosody/pitch consistency, but tripped 3 of 4 stop rules at step 6000 (`F0 12.7c` vs `12.0c`, `flutter 0.80 dB` vs `0.73 dB`, `buzz100 +1.4 dB` vs `+1.2 dB`, `PESQ 2.48` vs `2.51`) and would have required new C/WASM transformer code. Killed at step 6000.
- **[DROP] Checkpoint weight averaging (`avg.pt`) & flutter/phase-step losses:**
  - Averaging the last 4 fine-tune checkpoints gave zero measurable or audible gain. Direct `flutter` and `phase-step` losses traded F0 accuracy (`+0.4–0.55c`) for negligible flutter reduction (`-0.06 dB`).
- **[INSIGHT] Multi-speaker male voice cloning buzz/ticking:**
  - Cloning deep male voices (`p226`, `p232`) with `pre_v6` produced convincing timbre but had an 80 ms frame-boundary tick/buzz because `pre_v6` was pretrained before `--seg 32` and `--buzz`. Fix: 4,000-step all-VCTK polish with `--seg 32 --buzz 1.5 --pump 0.3` (`colab/decoder48_multi_clean.py`).

---

## 2. Voice LM (`FlowLM`), Prompting & Expressiveness

- **[WIN] Voice prompt curation + loudness/noise joining (`warm 20s`):**
  - Default file-order prompt (`p307_012 + 013`) sounded tense / "almost crying" because `013` was tenser than 60% of the speaker's clips.
  - Pure lowest-tension clips (`170 + 009`, 10 s) removed tension but sounded flatter.
  - Selecting warm, mid-low F0, low-roughness, high-CPP clips (`p307_024 + 086 + 382`, ~15 s / 183 KV frames), normalized to `-23 LUFS`, 15 ms fades, and joined with `0.15 s` of `-72 dB` room noise (never digital zeros) gave a dramatic jump in warmth and speaker fidelity.
- **[WIN] Raising FlowLM sampling temperature (`0.30 -> 0.50`):**
  - Pocket TTS's default `temp = 0.30` (`std = 0.547`) hugs the mode too tightly—producing flatter, more "TTS-like" delivery. Raising `temp` to **`0.50`** (`app/native/jni.c`) beat `0.30` by **`+0.83 / 10`** in blind 6-round testing (and turned a `2/10` hard sentence into `8/10`).
- **[INSIGHT] `english_18m_2026-10` uses `flow_type = "drifting"` (1-step head, no time step):**
  - Naive MSE fine-tuning on a 1-step drifting head collapses its noise dependence into a blurry mean predictor. Training must freeze `flow_net` and use **Energy Score** (strictly proper scoring rule: target distance minus pairwise sample repulsion across $K=8$ noise draws) to preserve stochastic expressiveness.
- **[DROP] Unanchored high-LR FlowLM LoRA (`r=16, lr=1e-4`, Expresso `read`):**
  - 1200 steps at `lr=1e-4` without a base-model anchor degraded articulation (wav2vec2 CTC caught slurred words like *"so mig you"*), and Expresso's `read` split contains read text rather than spontaneous laughs.
  - Replacement (`colab/flowlm_v3.py`): `nytopop/expresso-improv` (conversational laughs/sighs) + `eustlb/dailytalk` + tail-trimmed `p307`, gentle `r=8` LoRA at `lr=2e-5`, plus a base-model conditioning anchor (`0.3 * MSE(c, c_ref)`).
- **[BUG] Cross-sentence KV cache carry broke Sentence 2:**
  - Keeping `v->T` across sentences appended Sentence 2's text tokens *after* Sentence 1's post-EOS audio frames, pushing FlowLM out of its `[voice, text, audio]` training distribution and corrupting Sentence 2. Fixed by always resetting `v->T = T0` per sentence in `app/native/jni.c`.
- **[BUG] Mimi latent transpose in evaluation script:**
  - `m.mimi.encode_to_latent()` returns `(1, T, 32)` (not `(1, 32, T)`). Calling `.transpose(0, 1)` fed 32 transposed channel slices into the decoder, producing alien gibberish. Fixed with shape checks (`lat.shape[-1] == 32`).

---

## 3. Audio Polish, Text Rules & Portable C / WASM Engine

- **[BUG] Heavy trailing breaths & start-of-clip ticks (`app/native/jni.c`):**
  - Generating `tail = 3–5` extra frames (240–400 ms) after EOS (`s > -1`) gave FlowLM room to hallucinate loud trailing breaths, and cold-starting frame 0 occasionally ticked. Fixed with `tail = 2` (normal) / `3` (`<= 4` words), a **5 ms (240-sample) fade-in** on frame 0, and a **25 ms (1200-sample) fade-out** on the final frame.
- **[BUG] Ellipsis `...` caused long pauses/breaths (`Chat.java`):**
  - `Chat.java` only replaced `...` before lowercase letters (`\p{Ll}`), so `"Hold on... Okay"` left `...` untouched and made FlowLM stall (Round 4 dropped to `1/10`). Fixed by normalizing all `...` / `…` before any letter (`\p{L}`) to `, `.
- **[BUG] Catastrophic regex backtracking on long words (`Chat.java:68`):**
  - Path regex `(?:/?[\p{L}\p{N}_.@+-]+)*` had an optional `/` inside a `*` loop, causing $O(2^N)$ backtracking on 30+ letter words without slashes. Rewrote to non-ambiguous path segments; all 173 presets now normalize in 4.3 s.
- **[BUG] WASM Relaxed-SIMD FMA corruption (`web/build.sh`):**
  - Enabling `-mrelaxed-simd` gave ~10% faster WASM execution but produced corrupted audio in Node 22 on ARM64. Standard `-msimd128` without relaxed-SIMD is bit-clean and still runs ~2.8–3.6× real-time (~22 ms per 80 ms frame on a phone).
- **[BUG] TeaVM Harmony regex quirks (`web/build.sh`):**
  - TeaVM's bundled Harmony `java.util.regex` lacks `\p{N}` (typo in its table; `\p{Nd}` works), `\x{...}` (use `\u...`), and `\R` (use `(?:\r\n|[\r\n])`), plus `StringJoiner`, `Normalizer`, and `Matcher.replaceAll(Function)`. Isolated `Normalizer` behind `Norm.java` (`s.normalize()` in JS) and patched the 3 regex tokens at build time.
- **[WIN] Zero-dependency portable C library (`c/`):**
  - Abstracting the ~25 NEON intrinsics behind GCC/Clang 128-bit vector extensions (`c/doosha_simd.h`) + a ~100-line pure-C SentencePiece unigram tokenizer (`c/doosha.c`) made the exact same engine compile with one `cc -O3` command on ARM64, x86_64, RISC-V, and WebAssembly (`3.8 s` audio in `1.79 s` NEON / `3.21 s` portable 1-core on a phone).
