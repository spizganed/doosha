#!/bin/bash
# Branch of the gan run with the texture loss above 2 kHz (weight 40, about 9 % of the loss; idea from tiny-voca-it).
# Starts from runs/gan/last.pt; a second call resumes from runs/tex/last.pt.
# Why: the detail above 2 kHz is about 0.91 of the teacher (point-wise losses smooth it).
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/tex/last.pt ]; then start=(--resume runs/tex/last.pt); else start=(--init-from runs/gan/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/tex \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --gan-ratio 1.5 --weights '{"texture": 40.0}' --deadline-file deadline.json "${start[@]}"
echo EXIT 0
