# Recipe of the best model

The best model is `doosha-wide384-studio-eq`: the stage 8a student (`labels`, step 203000) paired with a 384-channel HiFTNet vocoder and noise head. It scores `4.214` real end-to-end TTS NISQA (`+0.145` over `joint-noise-avg-13500`) and `4.238` teacher-forced NISQA across 60 evaluation clips. It runs at `6.1x` real time on a Nothing Phone 3a CPU (3 threads, 44.6 MB FP32 ONNX, zero stalls).

## 1. Teacher data

1. `design.py` generates voice candidates with Qwen3-TTS VoiceDesign. The selected voice is `p04-s2`; `data/ref.wav` and `data/ref.txt` hold the clone prompt.
2. `python clone.py BATCH LINES.jsonl OUTDIR` synthesizes the lines in `data/` with Qwen3-TTS Base.
3. `train/filter.py` keeps clips with Whisper WER <= 15 %, speaking rate 6 to 22 chars/s, and no clipping.
4. `train/data-v3.sh` prepares features and aligns phonemes (36,236 training clips, 30 validation, 30 test).

## 2. Student

`train/run-v3.sh` and `train/run-v4.sh` train the student (192 channels, 6 encoder layers, 2 prosody layers, 5 acoustic layers) to step 203000 (`runs/labels/inference.pt`). `docs/model.md` describes the model.

## 3. Vocoder on student features

```bash
python train/gta.py --model runs/labels/inference.pt --annotations annotations-v2 --output features-gta
python -m hift.train --features features-gta --input hidden --output runs/hift-smallw \
  --channels 256 --resblock 2 --batch 16 --learning-rate 2e-5 --wavlm-weight 10 --multi-scale-mel
```

## 4. Joint fine-tune (256 ch warm-up -> 384 ch studio -> low-LR polish)

Start from the 256-channel joint checkpoint with a noise head (`runs/joint-ms-enc/last.pt`, or train from `hift-smallw/last.pt` with `--noise-head`).

1. Widen the generator from 256 to 384 channels (Net2Net function-preserving widening; preserves `noise`, `acoustic`, `frames_state`, and `anchor`):

```bash
python -m hift.widen runs/joint-ms-enc/last.pt runs/joint-wide384-studio/last.pt --channels 384
```

2. Train the 384-channel joint model for 3,800 steps with 5-scale mel loss, encoder adaptation, and 50 % predicted voicing and F0 conditioning (closes the train/inference gap):

```bash
python -m hift.joint --student runs/labels/inference.pt --output runs/joint-wide384-studio \
  --features-gta features-gta --batch 12 --learning-rate 2e-5 --student-learning-rate 2e-5 \
  --encoder-lr 5e-6 --wavlm-weight 12.0 --edge-weight 0.5 --multi-scale-mel --noise-head \
  --train-encoder --pred-voicing-prob 0.5 --pred-f0-prob 0.5 --reset-step --save-every 1000 --steps 3800
```

3. Run a low-LR studio polish from step 3800 with sibilant band balance (`--band-weight 0.5`) and saves every 250 steps:

```bash
python -m hift.joint --student runs/labels/inference.pt --output runs/joint-wide384-polish \
  --features-gta features-gta --batch 12 --learning-rate 5e-6 --student-learning-rate 5e-6 \
  --encoder-lr 1e-6 --noise-learning-rate 3e-5 --lr-half-life 1500 --wavlm-weight 12.0 \
  --edge-weight 0.2 --band-weight 0.5 --multi-scale-mel --noise-head --train-encoder \
  --pred-voicing-prob 0.5 --pred-f0-prob 0.5 --reset-step --save-every 250 --steps 1000
```

4. Average saves `500`, `750`, and `1000` (generator, noise head, acoustic stack, frame stack, and encoder):

```bash
python train/average.py --run runs/joint-wide384-polish --steps 500,750,1000 --name doosha-wide384-studio
```

## 5. Evaluation, matched EQ, and FP32 ONNX export

```bash
python -m hift.joint --student runs/labels/inference.pt --output runs/doosha-wide384-studio \
  --features-gta features-gta --render runs/doosha-wide384-studio/eval
python train/eqfile.py train/eval-small doosha-wide384-studio-1000 --fit 0-29
python train/full_eval.py train/eval-small doosha-wide384-studio-1000-eq joint-noise-avg-13500 bigvgan teacher \
  --run runs/doosha-wide384-studio
python -m hift.export --run runs/doosha-wide384-studio/last.pt \
  --output bench/models/doosha-wide384-studio-eq/onnx/model.onnx --eq train/eq-wide384-studio.json
python bench/bench.py doosha-wide384-studio-eq --threads 3
```

`bench/measure.py` wraps `bench/bench.py` and reports CPU cores and peak RAM.

## What did not work

- Pure text-to-mel OT-CFM from scratch without `FlowProsody` (`train/doosha_cfm.py`): leaks `+16` to `+21 dB` energy into mid-sentence pauses (`NISQA 3.63` to `3.97`).
- FP16 vocoder export (`--fp16-vocoder`): faster on ARM64 (`9.2x` vs `8.3x` RT), but adds `0.090` log-mel L1 error versus FP32. Keep FP32 for studio quality.
- DeepFilterNet denoiser, s/t-only focus loss, floor EQ, feature-space CFM decoder, and strong edge losses: see `train/AUDIT.md`.
