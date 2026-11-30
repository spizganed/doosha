# Recipe of the best model

The best model is `joint-noise-avg-13500`: the student of stage 8a (`labels`, step 203000) and HiFTNet small, fine-tuned together with a noise head, averaged over the saves 12500 to 13500. This page lists the steps and the scripts. `train/AUDIT.md` has the measurements behind each choice.

## 1. Teacher data

1. `design.py` makes voice candidates with Qwen3-TTS VoiceDesign. The picked voice is `p04-s2`; `data/ref.wav` and `data/ref.txt` are the clone prompt.
2. `python clone.py BATCH LINES.jsonl OUTDIR` reads the sentences of `data/` with Qwen3-TTS Base.
3. `train/filter.py` keeps a clip when Whisper reads it with a word error rate of 15 % or less, at 6 to 22 characters per second, without clipping.
4. `train/data-v3.sh` prepares the features and aligns the phonemes (36,236 training clips, 30 validation, 30 test).

## 2. Student

`train/run-v3.sh` and `train/run-v4.sh` train the student (config: `train/runs/labels/config.json` and `recipe.json`, 192 channels, 6 encoder layers, 2 prosody layers, 5 acoustic layers). The model of stage 8a is step 203000. `docs/model.md` describes the model and its options.

## 3. Vocoder on the student features

```
python train/gta.py --model runs/labels/inference.pt --annotations annotations-v2 --output features-gta
python -m hift.train --features features-gta --input hidden --output runs/hift-smallw --channels 256 --resblock 2 \
  --batch 16 --learning-rate 2e-5 --wavlm-weight 10
```

`train/run-hift.sh` has the other sizes (`big`, `mid`, `small`).

## 4. Joint fine-tune

`python -m hift.joint --student runs/labels/inference.pt --vocoder runs/hift-smallw/last.pt --features-gta features-gta --output runs/joint` (the acoustic stack of the student and the vocoder learn together). The saves 500 to 10500 of `runs/joint` came first. `joint-noise` then started from the state of 10500 with `--noise-head` and went on in these parts (the order matters, not the exact steps):

1. 0 to 2500: no extra loss.
2. 2500 to 7500: the sibilant band level loss (`--band-weight`) and the focus loss on stops, affricates and nasals (`--focus-weight 0.5`). Both did not help and are off in the best model.
3. 9000 to 11500: `--student-lr 3e-5`.
4. 11500 to 13500: `--train-frames` (the frame level of the student trains too, with a prosody anchor) and `--student-lr 1e-5`.

The average of the saves 12500, 13000 and 13500 is the best model (`python train/average.py --run runs/joint-noise --steps 12500,13000,13500 --name joint-noise-avg`). It is a chain, not a clean recipe: a run from the same start with only the last part is untested.

## 5. Export and the matched EQ

```
python train/eqfile.py train/eval-small joint-noise-avg-13500        # fits the EQ on clips 0-29
python -m hift.export --run <average>/last.pt --output bench/models/doosha-avg13500-eq/onnx/model.onnx --eq train/eq-avg13500.json
python bench/bench.py doosha-avg13500-eq --threads 4 --lines bench/lines10.txt
```

`bench/measure.py` runs `bench/bench.py` and reports CPU cores and RAM.

## What did not work

Wide vocoder (too slow), the DeepFilterNet denoiser, level and band losses on s and t, a floor EQ, a flow-matching decoder on the student features, and edge losses at two weights: see `train/AUDIT.md` 39 to 52.
