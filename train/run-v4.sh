#!/bin/bash
# v4 branch from v3 labels (8a, step 203000), in the container `rocm`. Usage: bash train/run-v4.sh NAME
#   soft: config-v4.json = config-v3.json + prior_gate (no pulses in breaths and pauses, in training too)
#         + pause_edge 6 (vowels before a pause end unvoiced, as the teacher's breathy tails)
#         + breath_db 10 (breaths at punctuation turned down by 10 dB in the training data)
# All keep the texture loss of the final run. Learning rate 1e-4 at the branch step, half every 8000 steps.
# A second call resumes from runs/NAME/last.pt.
set -e
name=$1
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own MIOPEN_FIND_MODE=FAST
cd train
case $name in
  soft) config=config-v4.json; extra=(); weights='{"texture": 40.0}' ;;
  *) echo "unknown branch $name"; exit 1 ;;
esac
if [ -f runs/$name/last.pt ]; then
  start=(--resume runs/$name/last.pt)
  base=$(python -c "import json; print(json.load(open('runs/$name/recipe.json'))['learning_rate'])")
else
  start=(--init-from runs/labels/last.pt --new-data)   # --new-data: allow a re-made annotation run
  step=$(python -c "import torch; print(torch.load('runs/labels/last.pt', map_location='cpu', weights_only=True)['step'])")
  base=$(python -c "print(1e-4 * 2 ** ($step / 8000))")
fi
python -m doosha.train --train annotations-v2/train.jsonl --validation annotations-v2/validation.jsonl --output runs/$name \
  --config $config --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --learning-rate "$base" --lr-half-life 8000 --weights "$weights" "${extra[@]}" "${start[@]}"
echo EXIT 0
