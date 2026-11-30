# Train and run Doosha yourself

Doosha trains in four parts. Each part has one script. This page says what each part needs, what we measured, and what to expect on a cloud GPU, on your own GPU (Linux, Windows, macOS) and on a phone. The steps of the best model are in `docs/RECIPE.md`.

| Part | Script | Needs | What we used |
| --- | --- | --- | --- |
| 1. Teacher speech | `design.py`, `clone.py`, `train/filter.py` | A GPU with 16 GB or more for Qwen3-TTS 1.7B | One AMD MI300X |
| 2. Student | `train/run-v3.sh`, `train/run-v4.sh` | A GPU | One AMD MI300X |
| 3. Vocoder | `train/gta.py`, `python -m hift.train` | A GPU | MI300X, 0.25 s per step (batch 16) |
| 4. Joint fine-tune | `python -m hift.joint` | A GPU with 24 GB | NVIDIA L4 and A10G, 1.0 to 1.2 s per step (batch 16) |

The data preparation (`train/data-v3.sh`: features, pitch, aligner) is mostly CPU work. With 30 workers it took about 30 minutes for 36,236 clips.

## Check your machine first

```
pip install -e ".[own,prepare]"
PYTHONPATH=train python scripts/bench_train_step.py --device cuda      # or cpu, mps
```

It times one step of the vocoder training (generator, two discriminators, mel and feature losses, synthetic input). The joint fine-tune is this step plus the student and the WavLM loss, so it is slower. The best model took about 24,000 steps of the joint fine-tune in all (10,500 for the first part, about 13,500 for the second): on an L4 that is about 8 hours and about 9 USD at 1.1 USD per hour.

## In the cloud

Any hourly GPU machine works: a virtual machine with a PyTorch image, or a serverless GPU container. We used an AMD MI300X droplet for parts 1 to 3 and Modal (L4 and A10G) for part 4.

1. Make the machine and get this repository on it. `pip install -e ".[own,prepare]"` and `python scripts/fetch_phonemizer.py`. Set `DIZIONE_DATA=$PWD/bench/phonemizer` and `DOOSHA_FRONTEND=own`.
2. Put the clips and the annotations on a disk that the job can see (a volume). Prepare them once (`train/data-v3.sh`) or copy `features-gta/` after part 3. `features-gta` is about 19 GB.
3. Run the script of the part. A second call with the same output folder resumes from `last.pt`, so a stopped machine loses little.
4. Save often (`--save-every 500`) and copy the saves off the machine. On a serverless volume, commit the volume at intervals: files written inside the container are not visible outside until then.
5. Stop the machine and delete the volume when you are done. A volume is billed while it exists, even when no job runs.

Cost from our runs: the L4 jobs cost about 1.1 USD per hour; a 2,000-step test of one loss idea took about 40 minutes. Try an idea for 2,000 steps and score it before you start a long run: most of our ideas did not help (`train/AUDIT.md`).

## On your own GPU

- Linux with an NVIDIA GPU (CUDA) or an AMD GPU (ROCm): the scripts are bash and Python and need nothing else. We ran them on ROCm (MI300X, in a container) and on CUDA (L4, A10G).
- Windows: use WSL2 with an NVIDIA GPU (the scripts are bash). Native Windows is untested here.
- macOS (Apple Silicon): PyTorch can use the GPU through `--device mps`. It is untested here. Some operators may fall back to the CPU, so run `scripts/bench_train_step.py --device mps` and look at the seconds per step before you plan a long run.
- A GPU with less memory than 24 GB: lower `--batch` (the joint fine-tune) or the frames of a batch (the student recipe). We did not test this.
- CPU only: it runs, but see the next part for how slow it is.

The measures (`train/ears.py`, `train/silence.py`, `train/patterns.py`) and the export (`python -m hift.export`) run on a CPU in minutes.

## On a phone

Running the model works well. Training does not.

- Running: the ONNX file (34.6 MB) runs at 7.5 to 9.8 times real time on 4 CPU threads of a Nothing Phone 3a (ONNX Runtime), with 252 MB of RAM and about 3.1 to 3.5 cores in use; on 1 thread 4.5 times real time. First audio comes after 0.5 to 0.7 s. `bench/bench.py` and `bench/measure.py` measure it. An app needs ONNX Runtime and a port of the text front end (`dizione` has a Python package and a JavaScript version).
- Training: one vocoder step at batch 2 (no student, no WavLM) took 39 s on the 4 big cores of the same phone (`scripts/bench_train_step.py --device cpu --batch 2 --threads 4`). That is about 20 s for each training sample, about 260 times slower per sample than an L4. The joint fine-tune would take about 3 months. A few hundred steps to adapt a model is possible, a full training is not. The phone also runs out of memory at batch 16 (the discriminators are 41 M parameters against 2.2 M for the generator).
- Practical split: train on a GPU, export (`python -m hift.export`), run on the phone.

## Where it can go wrong

- The student and the vocoder must use the same annotations and the same front end (`DOOSHA_FRONTEND=own`): a checkpoint refuses tokens from another front end.
- Do not run two trainings on one GPU if the first already fills it: each takes more time.
- An ONNX export needs PyTorch 2.x and the fixed DC-phase convention in `train/hift/stft.py` (without it, onnxruntime and PyTorch disagree and the audio is wrong).
