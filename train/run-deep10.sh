#!/bin/bash
# Branch of the deep run with 10 instead of 8 ConvNeXt blocks in the Vocos head (config-deep10.json).
# Same data and annotations as run-full.sh. Starts from runs/deep/last.pt with --init-from;
# a second call resumes from runs/deep10/last.pt. Run it in the container `rocm`.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/deep10/last.pt ]; then start=(--resume runs/deep10/last.pt); else start=(--init-from runs/deep/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/deep10 \
  --config config-deep10.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
