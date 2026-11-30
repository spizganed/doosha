#!/bin/bash
# Branch of the gan run with the anti-wrapped phase time-difference loss (APNet/APNet2), weight 1.
# Starts from runs/gan/last.pt; a second call resumes from runs/ptd/last.pt.
# Why: the magnitude losses and the GAN reach the phase only indirectly.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/ptd/last.pt ]; then start=(--resume runs/ptd/last.pt); else start=(--init-from runs/gan/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/ptd \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --gan-ratio 1.5 --weights '{"phase_td": 1.0}' --deadline-file deadline.json "${start[@]}"
echo EXIT 0
