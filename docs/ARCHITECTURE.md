# Architecture

Doosha synthesizes 24 kHz English speech in one voice. A small student model (originally derived from tiny-voca, see `NOTICE`) and a HiFTNet neural vocoder compile into a single ONNX graph that runs on a phone CPU.

## Parts

| Part | Where | Job |
| --- | --- | --- |
| Teacher | `clone.py`, `design.py` | Generates synthetic training speech from one Qwen3-TTS voice. |
| Data | `train/filter.py`, `train/data-v3.sh` | Filters with Whisper, extracts features, and aligns phonemes (`src/doosha/prepare.py`). |
| Student | `src/doosha/model.py` | Text encoder, flow-matching durations/prosody, and frame prosody/acoustic transformers. |
| Vocoder | `train/hift/models.py` | HiFTNet generator (`256` or `384` channels): sine source, convolutions, and convolutional 16-point iSTFT (`train/hift/stft.py`). |
| Widening | `train/hift/widen.py` | Function-preserving Net2Net widening (`256 -> 384` channels) preserving noise head and student states. |
| Noise head | `train/hift/joint.py` (`NoiseHead`) | Predicts 5 voiced aperiodicity bands per frame from acoustic features and noise (`train/hift/aperiodicity.py`). |
| Joint fine-tune | `train/hift/joint.py` | Trains student acoustic/frame/encoder layers jointly with HiFTNet, multi-scale mel, WavLM, edge, band, and GAN losses; supports predicted voicing/F0 conditioning. |
| Weight averaging | `train/average.py` | Averages generator, noise head, acoustic, frame, and encoder weights across late low-LR saves. |
| Export | `train/hift/export.py` | Exports one ONNX graph: student, noise head, HiFTNet generator, and optional 255-tap matched EQ FIR. |
| Runtimes & bench | `bench/bench.py`, `bench/measure.py`, `runtime/node/` | Python and Node.js ONNX Runtime inference and phone benchmarks (RT factor, latency, CPU cores, RAM). |
| Evaluation | `train/full_eval.py`, `train/nisqa_eval.py`, `train/ears.py`, `train/silence.py`, `train/edgegap.py`, `train/patterns.py` | Studio objective battery: NISQA v2 (teacher-forced and real E2E TTS), DNSMOS P.835/P.808, PESQ-WB, STOI, MCD, WavLM-SV speaker similarity, and spectral/silence diagnostics. |
| Experimental CFM | `train/doosha_cfm.py`, `train/hift/mel100.py` | Standalone text-to-100-band-mel OT-CFM prototype and BigVGAN-compatible 100-band mel extractor. |
| Web & A/B compare | `site/`, `compare/server.py` | Browser demo (ONNX Runtime Web + Pyodide `dizione`) and blind A/B listening rounds. |

## Flows

Synthesis (single ONNX graph):
1. Phonemes and stress pass through the text encoder; the flow head samples durations and token prosody.
2. Tokens expand to frames; the prosody stack predicts pitch, voicing, and energy; the acoustic stack outputs 192 features per frame.
3. `NoiseHead` appends 5 voiced aperiodicity channels (197 channels total).
4. HiFTNet (`384` channels in `doosha-wide384-studio-eq`) combines the features, pitch, and voicing into STFT magnitude/phase (hop 4) and runs convolutional iSTFT to 24 kHz audio (256 samples/frame).
5. The 255-tap matched EQ FIR applies the final spectral tilt.

Vocoder & joint training:
1. `train/gta.py` extracts ground-truth-aligned student features (`features-gta`).
2. `python -m hift.train` trains HiFTNet on `features-gta` with multi-scale mel, GAN, feature-matching, and WavLM losses.
3. `python -m hift.widen` expands the generator from 256 to 384 channels without changing its output.
4. `python -m hift.joint` trains the vocoder, noise head, and student together (with `--pred-voicing-prob 0.5 --pred-f0-prob 0.5` to match inference), followed by a low-LR polish and `train/average.py`.

## Why it is built this way

- Conditioning HiFTNet on student hidden features (not mels) preserves fine acoustic detail and removes the Vocos breath buzz.
- Convolutional STFT/iSTFT with a fixed `+pi` DC/Nyquist phase convention keeps ONNX Runtime output identical to PyTorch.
- Training with 50 % student-predicted voicing and F0 (`--pred-voicing-prob`, `--pred-f0-prob`) closes the gap between teacher-forced evaluation and real end-to-end TTS (`4.238` TF vs `4.214` E2E).
- `ExportableHift` keeps the same 6 inputs and 2 outputs as `src/doosha/export.py`, so Python, Node, and browser runtimes swap models without code changes.
