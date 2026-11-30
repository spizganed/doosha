#!/bin/bash
# Branch of the deep run with a stronger GAN: --gan-ratio 1.5 instead of 0.7 (the adversarial
# gradient at the waveform is 1.5 times the reconstruction gradient). Starts from runs/deep/last.pt;
# a second call resumes from runs/gan/last.pt. Why: the L1 losses give an average, smooth texture.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/gan/last.pt ]; then start=(--resume runs/gan/last.pt); else start=(--init-from runs/deep/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/gan \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --gan-ratio 1.5 --deadline-file deadline.json "${start[@]}"
echo EXIT 0
