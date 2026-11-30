#!/bin/bash
# v3 branches from the final run (step 162500), in the container `rocm`. Usage: bash train/run-v3.sh NAME
#   labels: the label fixes only (config-v3.json: voicing_edge 2, lead_in_frames 14; the pitch fill is always on)
#   highs:  labels + high-band critics + high-envelope loss
#   window: highs + a 21 ms synthesis window (config-v3w.json: vocos_fft 512)
#   windowonly: labels + the 21 ms window, without the high-band critics and loss (they lowered the
#               high-band kurtosis in highs and window: 3.6 to 3.7 against 3.9)
# All keep the texture loss of the final run. Learning rate 1e-4 at the branch step, half every 8000 steps.
# A second call resumes from runs/NAME/last.pt.
set -e
name=$1
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own MIOPEN_FIND_MODE=FAST
cd train
case $name in
  labels) config=config-v3.json; extra=(); weights='{"texture": 40.0}' ;;
  highs) config=config-v3.json; extra=(--high-critics); weights='{"texture": 40.0, "high_envelope": 2.0}' ;;
  window) config=config-v3w.json; extra=(--high-critics); weights='{"texture": 40.0, "high_envelope": 2.0}' ;;
  windowonly) config=config-v3w.json; extra=(); weights='{"texture": 40.0}' ;;
  *) echo "unknown branch $name"; exit 1 ;;
esac
if [ -f runs/$name/last.pt ]; then
  start=(--resume runs/$name/last.pt)
  base=$(python -c "import json; print(json.load(open('runs/$name/recipe.json'))['learning_rate'])")
else
  start=(--init-from runs/final/last.pt --new-data)
  step=$(python -c "import torch; print(torch.load('runs/final/last.pt', map_location='cpu', weights_only=True)['step'])")
  base=$(python -c "print(1e-4 * 2 ** ($step / 8000))")
fi
python -m doosha.train --train annotations-v2/train.jsonl --validation annotations-v2/validation.jsonl --output runs/$name \
  --config $config --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --learning-rate "$base" --lr-half-life 8000 --weights "$weights" "${extra[@]}" "${start[@]}"
echo EXIT 0
