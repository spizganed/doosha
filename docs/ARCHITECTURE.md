# Architecture

Doosha makes speech in one voice. A text goes through a small student model (code that began as tiny-voca by Muhammed Nazeem, see `NOTICE`) and a neural vocoder (HiFTNet) to a 24 kHz waveform. The whole path is one ONNX graph that runs on a phone CPU.

## Parts

| Part | Where | Job |
| --- | --- | --- |
| Teacher | `clone.py`, `design.py` | Qwen3-TTS makes the synthetic speech of one designed voice. |
| Data | `train/filter.py`, `train/data-v3.sh` | Whisper filter, then `src/doosha/prepare.py` prepares the features and aligns the phonemes. |
| Student | `src/doosha/model.py` | Text encoder, flow-matching prosody, durations, two frame transformers. |
| Vocoder | `train/hift/models.py` | HiFTNet generator: a sine source from the pitch, convolutions, an inverse STFT of 16 points made of convolutions (`train/hift/stft.py`). |
| Noise head | `train/hift/joint.py` (`NoiseHead`) | Samples 5 aperiodicity bands for each frame, from the features and random noise. |
| Joint fine-tune | `train/hift/joint.py` | The acoustic stack (and with `--train-frames` the frame level) of the student and the vocoder learn together with the vocoder losses. |
| Export | `train/hift/export.py` | One ONNX graph: student frames, noise head, vocoder, optional matched EQ as an FIR filter. |
| Phone bench | `bench/bench.py`, `bench/measure.py` | Speed, CPU cores and RAM on the phone. |
| Measures | `train/ears.py`, `train/silence.py`, `train/patterns.py`, `train/quality.py`, `train/edgegap.py` | Listening measures against the teacher. |
| Web site | `site/`, `scripts/build_site.sh`, `scripts/deploy_site.sh` | A page that runs the model in the browser (ONNX Runtime Web, the dizione front end in Pyodide, one thread), with audio samples. Published from the gh-pages branch, which also holds the model file. |
| Compare page | `compare/server.py` | Blind A/B rounds for the user (`compare/make_round.py`). |

## Flows

Synthesis (the ONNX graph):
1. Phonemes and stress go through the encoder. A flow samples the durations and the token prosody.
2. Tokens expand to frames. The prosody stack predicts pitch, voicing and energy. The acoustic stack makes 192 features for each frame.
3. The noise head adds 5 aperiodicity channels (voiced frames only).
4. The generator gets the features, the pitch and the voicing. Its sine source and the features give the magnitude and phase of an STFT with a hop of 4 samples. The inverse STFT gives the waveform (256 samples for each frame).
5. The matched EQ filter (255 taps) gives the last tilt.

Training of the vocoder:
1. `train/gta.py` runs the student with the recorded durations and writes its frame features next to the recording (`features-gta`).
2. `python -m hift.train` trains the vocoder on them (mel, GAN, feature matching, WavLM losses).
3. `python -m hift.joint` continues with the acoustic stack of the student trainable. `train/average.py` averages saves for the best model.

## Why it is built this way

- The vocoder takes the student features, not a mel: the features carry what the student can predict, and the vocoder learns to read them. The student's own Vocos head had a buzz in breaths.
- The STFT is made of convolutions so that ONNX can export it. The DC and Nyquist phase use one convention (+pi for a negative real part): onnxruntime and PyTorch otherwise give -pi and +pi, and the vocoder reads the phase as it is.
- `ExportableHift` only replaces the waveform head of the `Exportable` of `src/doosha/export.py`, so the inputs and outputs are the same as the other models and the phone code needs no change.
- Measures decide first, the user's ear second. A new model must win NISQA with no worse breath level, mel or s/t level (`train/AUDIT.md`).

## What the tests showed (details in `train/AUDIT.md`)

- A flow-matching mel decoder on the student features (`train/cfm.py`) did not close the stop and floor gaps, so the gaps are not from regression averaging in the acoustic stack.
- The floor gap of the models is in the frame next to speech (edges), not in the deep floor. Loss weights on those frames trade it for breath level.
