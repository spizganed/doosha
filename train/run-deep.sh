#!/bin/bash
# Branch of the phase run with 8 instead of 6 ConvNeXt blocks in the Vocos head (config-deep.json).
# Same data and annotations as run-full.sh. Starts from runs/phase/last.pt with --init-from;
# a second call resumes from runs/deep/last.pt. Run it in the container `rocm`.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/deep/last.pt ]; then start=(--resume runs/deep/last.pt); else start=(--init-from runs/phase/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/deep \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
