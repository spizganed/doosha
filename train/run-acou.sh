#!/bin/bash
# Branch of the deep run with 7 instead of 5 acoustic (frame transformer) layers (config-acou.json).
# Same data and annotations as run-full.sh. Starts from runs/deep/last.pt with --init-from;
# a second call resumes from runs/acou/last.pt. Run it in the container `rocm`.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/acou/last.pt ]; then start=(--resume runs/acou/last.pt); else start=(--init-from runs/deep/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/acou \
  --config config-acou.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
