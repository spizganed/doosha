# Doosha v4 Training & Export Recipe

This document records the exact architecture, training stages, voice prompt curation, and binary export format used to produce Doosha's 48 kHz voice (`model.bin`).

---

## 1. Architecture Overview

Doosha splits TTS into two lightweight models that run end-to-end in C:

1. **Voice LM (`FlowLM`, ~18M params):** Kyutai Pocket TTS (`english_18m_2026-10`), an 8-layer `d=512` causal Transformer with a 1-step `drifting` MLP head (`flow_net`) generating 32-dim Mimi latents at **12.5 Hz** (80 ms/frame).
2. **48 kHz Streaming Vocoder (`Decoder48`, 18.48M params):** Defined in [`model/decoder48.py`](model/decoder48.py).
   - 3-frame causal context conv (`512 x 96`) -> 3× hierarchical `2×` upsampling ConvNeXt stages (`12.5 -> 25 -> 50 -> 100 Hz`, hop `480` samples @ 48 kHz) -> 7 ConvNeXt residual blocks -> linear STFT head (`n_fft=1920`, `hop=480`) -> causal overlap-add iSTFT.
   - Streaming latency: `LAG = 1024` samples (~21 ms) decoder lookahead + one 80 ms frame.

---

## 2. Decoder Training (`Decoder48`)

### Stage 1: Multi-speaker 48 kHz Pretraining (`pre_v6`)
- **Data:** VCTK 48 kHz (excluding `p299`, `p303`, `p341` for unseen-speaker validation), pre-encoded with Pocket TTS's Mimi encoder (`24 kHz` downsampled input -> 12.5 Hz 32-dim latents paired with 48 kHz ground-truth audio).
- **Losses & Discriminators:** Multi-resolution Mel loss + 0–6 kHz low-band SC/power loss (`--lowband 4.5,30`) + hierarchical Multi-Period Discriminator (`--mpd24`, 24 kHz branch) + Multi-Resolution STFT Discriminators (`--gan --hier`).
- **Script:** [`colab/decoder48_v6.py`](colab/decoder48_v6.py) (`model/train_decoder48.py`), 29,000 steps on NVIDIA L4.
- **Unseen-speaker validation (`pre_v6` step 29000):** `F0 12.0c`, `PESQ 2.51`, `flutter 0.73 dB`, `buzz100 +1.2 dB`.

### Stage 2: Target Speaker Fine-Tune (`ft_v6_pure`)
Starting from `pre_v6` step 29000 **with discriminators restored** (`ft_init.pt`):
- **Data mix:** `--mix 0.90,0.10` (90% VCTK `p307` excluding `data/p307_holdout.txt`, 10% multi-speaker VCTK regularizer).
- **Segment length:** `--seg 32` (2.56 s per crop — critical for breathy/long-phrase stability and 2048-frame buzz loss alignment).
- **Losses:** `--gan --hier --mpd24 --lowband 4.5,30 --buzz 1.0` (no `pump` or `harm` smoothing; stripping those preserved vocal warmth and beat heavier smoothing in both PESQ and blind listening).
- **Schedule:** 6,000 steps, `--batch 12`, `--lr 5e-5` with 200-step linear warm-up and cosine decay (~2 h on L4 at `1.17 s/it`).
- **Script:** [`colab/decoder48_ft2.py`](colab/decoder48_ft2.py).

#### Held-out `p307` validation (`data/p307_holdout.txt`)
| Checkpoint | PESQ (ALL) | PESQ (`breathy`) | Mel | LogMag | HF>12k | `buzz100` | F0 | VUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ft_v6` (3k, seg 16, 70/30) | 2.55 | — | 0.4368 | 0.8015 | 0.8032 | +2.1 dB | 10.0c | 0.058 |
| `ft_v6_bph` (3k, seg 16, 70/30) | 2.50 | 2.53 | 0.4373 | 0.8010 | 0.8026 | +1.4 dB | 10.0c | 0.060 |
| `ft_v6_bph_long` (6k, seg 32, 85/15) | 2.59 | 2.56 | 0.4256 | 0.7883 | 0.7900 | +1.7 dB | 10.0c | 0.055 |
| **`ft_v6_pure` (6k, seg 32, 90/10, buzz 1.0)** | **2.61** | **2.60** | **0.4248** | **0.7879** | **0.7886** | **+1.5 dB** | **10.0c** | **0.054** |

---

## 3. Voice Prompt Curation & Inference Settings

- **Voice prompt (`warm 20s`):** Three non-holdout `p307` clips selected for warm mid-low pitch (`F0 14.9–15.4`), low roughness (`< 0.04`), and high harmonic clarity (`CPP > 19`): `p307_024`, `p307_086`, `p307_382` (~15 s total, 183 KV frames).
- **Prompt joining ([`app/export.py`](app/export.py)):** Loudness-normalized to `-23 LUFS` (`pyloudnorm`), trimmed around speech edges, 15 ms linear fade-in/out, joined with `0.15 s` of `-72 dB` Gaussian room noise (never digital zeros).
- **FlowLM sampling ([`app/native/jni.c`](app/native/jni.c)):**
  - `temperature = 0.50` (beat `0.30` by `+0.83 / 10` in blind A/B — warmer and more human, less generic-TTS).
  - **Cross-sentence KV carry:** keeps prior sentence KV states within the same utterance (up to `CAP - 96`), resetting to the voice prompt `T0` on new utterances.
  - **EOS tail:** `2` frames (normal) or `3` frames (short `<= 4` word utterances) after `s > -1`, with a 25 ms linear fade-out on the final frame to eliminate trailing breath artifacts.

---

## 4. Exporting `model.bin`

```bash
python app/export.py path/to/ft_v6_pure/step6000.pt
```

Writes `app/build/assets/model.bin` (~78.7 MB) and `tokens.txt` (98 KB):
- Header: 4-byte little-endian magic `0x34485344` (`"DSH4"`).
- Followed by 221 tensors (`111` FlowLM weights + `106` Decoder48 weights + token embeddings + precomputed voice prompt KV cache + `emb_mean` + `emb_std`).
- Each tensor: `int32 type` (`0 = fp32`, `1 = fp16`), `int32 count`, raw bytes padded to 4-byte alignment.
- Linear projections in FlowLM attention/FFN, Decoder48 pointwise convs (`pw1`, `pw2`), and the KV cache are stored in `fp16`; norms, biases, depthwise convs, and flow head stay `fp32`.

---

## 5. Lessons Learned (What Didn't Work)

- **Latent Transformer (`v7`, `colab/decoder48_v7.py`):** Adding 2 transformer layers over Mimi latents degraded all validation metrics at step 6000 (`F0 12.7c`, `flutter 0.80 dB`, `buzz100 +1.4 dB`, `PESQ 2.48` vs `v6`'s `12.0c / 0.73 / +1.2 / 2.51`). Dropped.
- **Heavy smoothing losses (`pump` + `harm`):** Helped metrics at `seg 16`, but at `seg 32` + 6k steps, plain `--buzz 1.0` (`ft_v6_pure`) beat `ft_v6_bph_long` on both PESQ (`2.61` vs `2.59`) and blind human preference.
- **Unanchored high-LR FlowLM LoRA (`lr=1e-4`, Expresso `read`):** Slurred articulation and still read laughs literally. Next experiment ([`colab/flowlm_v3.py`](colab/flowlm_v3.py)) uses `nytopop/expresso-improv` (conversational) + `eustlb/dailytalk` + tail-trimmed `p307`, gentle `r=8` LoRA at `lr=2e-5`, and a base-model conditioning anchor loss (`0.3 * MSE(c, c_ref)`).
- **WASM Relaxed SIMD FMA:** Produced ~10% faster code but corrupted audio output in Node 22 on ARM64; standard `-msimd128` without relaxed-SIMD is used instead.
