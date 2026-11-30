#!/bin/bash
# Branch of the full run with the harmonic prior in the Vocos head (config-harm.json).
# Same data and annotations as run-full.sh. Starts from runs/full/last.pt with --init-from;
# a second call resumes from runs/harm/last.pt. Run it in the container `rocm`.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/harm/last.pt ]; then start=(--resume runs/harm/last.pt); else start=(--init-from runs/full/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/harm \
  --config config-harm.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
