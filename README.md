# Doosha

Doosha is a small English text-to-speech model with one voice. It runs on a phone CPU at 7.5 to 9.8 times real time and speaks the first words after about 0.6 s. The name is the Polish word *dusza* ("soul"; its little cousin *duszek* is a small ghost), spelled the way English reads it: doo-sha. The mascot is a ghost with a flame for a head. **Try it in your browser: https://spizganed.github.io/doosha/**

**The voice:** a young adult woman, about 20 years old. Soft and slightly husky, warm, kind and caring, elegant and a little mature, with slow and clear diction. It was designed with the Qwen3-TTS VoiceDesign model from a written description (`prompts.txt`, line 5); it is not a recording or an imitation of a real person.

A large teacher (Qwen3-TTS) read 36,236 sentences in that voice. A small student (`src/doosha`) and a neural vocoder (HiFTNet, `train/hift`) learned from it. Part of the code began as a copy of tiny-voca by Muhammed Nazeem (Apache 2.0) and of HiFTNet (MIT); `NOTICE` credits every source.

## State

- Best model: `joint-noise-avg-13500`: the student and HiFTNet small, fine-tuned together with a noise head, averaged over the saves 12500 to 13500, with a matched EQ built in (`train/eq-avg13500.json`). One ONNX file of 34.6 MB. The model files are not in this repository yet; they will be published separately (a Hugging Face page and a release).
- Speed on a Nothing Phone 3a (ONNX Runtime, CPU): 4 threads 7.5 to 9.8x real time, worst line 5.1x, first audio 0.5 to 0.7 s, 252 MB of RAM at the peak, about 3.1 to 3.5 cores; 1 thread 4.5x. `bench/bench.py`, `bench/measure.py`.
- Quality against the teacher: NISQA 4.10 (the teacher 4.59). In a blind round it beat the previous best 5 to 2 (9 pairs the same).
- Open faults: the teacher is softer, cleaner and fuller. Stops at the end of a phrase, the loud t of tʃ and dʒ (+2 to +3 dB), nasals after a pause, and a floor about 10 dB too loud in the frame next to speech. They are not from the vocoder, the acoustic stack or regression averaging. `train/AUDIT.md` (47 to 52) has the tests.

## How it works

1. `design.py` makes voice candidates (VoiceDesign). `clone.py` reads sentences in the picked voice (Base). `train/filter.py` keeps a clip when Whisper reads it with a word error rate of 15 % or less, at 6 to 22 characters per second, without clipping.
2. `src/doosha/prepare.py` prepares the features (mel, wave, pitch, voicing, energy) and `src/doosha/annotate.py` aligns the phonemes (`facebook/wav2vec2-lv-60-espeak-cv-ft`).
3. The student trains: text encoder, flow-matching prosody, duration predictor, two frame transformers. `docs/model.md` describes it.
4. The vocoder trains on the frame features of the student (`train/gta.py`, `python -m hift.train`), then student and vocoder train together (`python -m hift.joint`). `train/average.py` averages saves.
5. The whole synthesis exports to ONNX (`python -m hift.export`). `docs/ARCHITECTURE.md` has the parts and flows, `docs/RECIPE.md` the steps of the best model, `docs/TRAINING.md` how to run them in the cloud, on your own GPU (Linux, Windows, macOS) and on a phone.

## Install and use

`pip install -e ".[own,prepare]"` in a Python 3.10+ environment with PyTorch. The phonemizer data: `python scripts/fetch_phonemizer.py`, then `export DIZIONE_DATA=$PWD/bench/phonemizer DOOSHA_FRONTEND=own`. Tests: `python -m pytest tests` (leave `DOOSHA_FRONTEND` unset: a test of the default front end fails when it is `own`; `test_onnx_runs_at_other_lengths` fails with PyTorch 2.15 and ONNX Runtime 1.32 and is not understood yet; `tests/test_alignment.py` needs a working torchaudio).

To run an exported model (the files are not published yet; `python -m hift.export` makes one from a checkpoint): `python bench/bench.py MODEL_FOLDER --threads 4` (a folder in `bench/models/` with `onnx/model.onnx`). The compare page (`python compare/server.py`, port 48790) plays any model, runs long texts and blind A/B rounds.

## Evaluate

- Against the teacher, on the 60 held-out clips in `train/eval-small/`: `train/ears.py` (all listening measures in one table), `silence.py` (floor), `patterns.py` (by phoneme), `quality.py` (NISQA and others), `edgegap.py`, `teacherspread.py`, `hnr60.py`, `breath.py`, `crackle.py`, `gap.py`. `python -m hift.evaluate eval-small CHECKPOINT...` renders them.
- On an ONNX export: `train/metrics.py`, `audit.py`, `battery.py`, `identity.py`.
- Measures and ears disagreed several times: a listening round on the compare page decides.

## Files

- `prompts.txt`, `design.py`, `clone.py`, `data/` (the sentences, see `data/README.md`): the voice and the teacher speech.
- `src/doosha/`: the student (model, data, training, inference, ONNX export). `tests/`, `scripts/`.
- `train/`: data and training scripts (`data-v3.sh`, `run-*.sh`, `config-*.json`), `hift/` (the vocoder, the joint fine-tune, the export), the measures, `AUDIT.md` (what we tried and learned).
- `site/`: the web site (a demo that runs the model in the browser; `scripts/build_site.sh`, `scripts/deploy_site.sh`). `bench/`: speed tests. `compare/`: the compare page. `docs/`: architecture, recipe, training, model card draft.

## Plan

1. The app loads the ONNX model (the phone code is not in this repository).
2. The edge loss (`hift.joint --edge-weight`, AUDIT 51 and 52): a weight between the two versions, and a longer run.
3. Studio quality: fine-tune a pretrained clean 24 kHz vocoder on the student features.
4. Later: front-end fixes ("README", "2m 30s", "localhost:8080"), streaming per clause for assistant use.

The output stays at 24 kHz, because Qwen3-TTS gives 24 kHz.

## License and credits

Apache License 2.0 (`LICENSE`), except `train/hift/` (HiFTNet, MIT, with a BSD 3-Clause header in `train/hift/stft.py`). `NOTICE` lists the projects that Doosha copies from or uses (tiny-voca, dizione, HiFTNet, Qwen3-TTS, WavLM, Whisper, BigVGAN and others) and the sources of the sentences (Mozilla Common Voice, CC0; the tiny-voca dataset, CC BY 4.0).
