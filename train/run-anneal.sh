#!/bin/bash
# Branch of the deep run with a falling learning rate: 1.5e-4 at the branch step,
# then half every 10000 steps (the recipe gives lr = base * 0.5 ** (step / half_life),
# so base is set from the step of the checkpoint). Same model as config-deep.json.
# Starts from runs/deep/last.pt with --init-from; a second call resumes from runs/anneal/last.pt.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/anneal/last.pt ]; then
  start=(--resume runs/anneal/last.pt)
  base=$(python -c "import json; print(json.load(open('runs/anneal/recipe.json'))['learning_rate'])")
else
  start=(--init-from runs/deep/last.pt)
  step=$(python -c "import torch; print(torch.load('runs/deep/last.pt', map_location='cpu', weights_only=True)['step'])")
  base=$(python -c "print(1.5e-4 * 2 ** ($step / 10000))")
fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/anneal \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --learning-rate "$base" --lr-half-life 10000 --deadline-file deadline.json "${start[@]}"
echo EXIT 0
