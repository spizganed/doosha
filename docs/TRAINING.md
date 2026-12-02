# Train and run Doosha yourself

Doosha trains in four parts. This guide covers local GPUs, cloud GPUs, Google Colab Pro, and phone inference. `docs/RECIPE.md` lists the exact commands of the best model (`doosha-wide384-studio-eq`).

| Part | Script | Needs | Measured throughput |
| --- | --- | --- | --- |
| 1. Teacher speech | `design.py`, `clone.py`, `train/filter.py` | GPU >= 16 GB (Qwen3-TTS 1.7B) | AMD MI300X |
| 2. Student | `train/run-v3.sh`, `train/run-v4.sh` | GPU | AMD MI300X |
| 3. Vocoder | `train/gta.py`, `python -m hift.train` | GPU | MI300X, 0.25 s/step (batch 16) |
| 4. Joint fine-tune & polish | `python -m hift.joint` | GPU >= 16 GB (9 GB VRAM at batch 12) | NVIDIA L4, 0.70 s/step (BF16/TF32, 384 ch) |

Data preparation (`train/data-v3.sh`: features, pitch, aligner) is CPU-bound and takes ~30 minutes on 30 workers for 36,236 clips.

## Check your machine first

```bash
pip install -e ".[own,prepare]"
PYTHONPATH=train python scripts/bench_train_step.py --device cuda      # or cpu, mps
```

`train/hift/joint.py` uses PyTorch `unfold` RMS, 4-thread prefetch, GPU-batched `aperiodicity_batch`, length-bucketed batching, TF32, `cudnn.benchmark`, and BF16 autocast on the student, discriminators, and WavLM (HiFT generator stays FP32). On an NVIDIA L4, a 384-channel joint fine-tune runs at `0.70 s/step` (`8.9 GB` VRAM at batch 12). The full 384-channel studio stage (`3,800` steps) plus low-LR polish (`1,000` steps) takes ~1 hour on one L4.

## On Google Colab Pro with Google Drive

1. Configure `rclone` with your own Google Cloud OAuth Desktop client (`~/.config/rclone/rclone.conf`) and store `features-gta` (`11.4 GB` zip), `annotations-v2`, `eval-ref`, `phonemizer`, and `labels-inference.pt` under `gdrive:doosha/data/`.
2. Pull assets Google-to-Google inside the Colab VM with `rclone`, and sync `last.pt`, `g-*.pt`, `student-*.pt`, and eval reports back after every chunk (`colab/gdrive-joint-session.sh`).
3. Run `train/full_eval.py` (NISQA v2, DNSMOS P.835/P.808, PESQ-WB, STOI, MCD, WavLM-SV speaker cosine, and real end-to-end TTS NISQA) between 45-minute chunks so regressions stop early.
4. Always terminate the VM (`colab stop`) when finished to avoid idle compute-unit charges.

## On another cloud GPU or your own GPU

- **Linux (NVIDIA CUDA or AMD ROCm)**: install `pip install -e ".[own,prepare]"`, fetch the phonemizer (`python scripts/fetch_phonemizer.py`), export `DIZIONE_DATA` and `DOOSHA_FRONTEND=own`, and run the commands in `docs/RECIPE.md`. Re-running with the same `--output` resumes from `last.pt`.
- **Windows**: use WSL2 with an NVIDIA GPU. Native Windows is untested.
- **macOS (Apple Silicon)**: test `--device mps` with `scripts/bench_train_step.py --device mps` before starting a long run.
- **Smaller GPUs (< 16 GB VRAM)**: reduce `--batch` (e.g. `8` or `6`).
- **Evaluation and export**: `train/full_eval.py`, `train/ears.py`, `train/silence.py`, `train/patterns.py`, and `python -m hift.export` run on CPU or GPU in minutes.

## On a phone

Inference is fast on phone CPUs; training belongs on a GPU.

- **Inference (`doosha-wide384-studio-eq`, 44.6 MB FP32 ONNX)**: runs at `6.1x` real time (`4.5x` worst line, zero stalls) across 100 audiobook lines (`420.4 s` speech in `69.2 s`) on 3 threads of a Nothing Phone 3a (ONNX Runtime CPU), with `0.79 s` load, `1.09 s` first audio, `2.76` average cores, and `286 MB` peak RAM (`249 MB` mean). The smaller 256-channel model (`34.6 MB`) runs at `9.6x` real time (`0.63 s` first audio).
- **Training**: one vocoder step at batch 2 takes `39 s` on phone CPU (`~260x` slower per sample than an L4). Train and export on a GPU, then copy only `model.onnx` and `model.json` to the phone.

## Where it can go wrong

- Keep the same annotations and text frontend (`DOOSHA_FRONTEND=own`) across student, vocoder, and inference; checkpoints reject mismatched frontend fingerprints.
- Keep `train/hift/stft.py` DC/Nyquist phase convention (`+pi` for negative real parts) intact for PyTorch/ONNX Runtime parity.
- Keep the HiFT generator in FP32 during training and export; FP16 vocoder weights degrade log-mel L1 by `0.090`.
