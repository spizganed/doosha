#!/bin/bash
# Full run on the AMD server: all P4 clips, flow prosody and a 6-layer encoder (config-full.json).
# Layout: /shared-docker/voice/{src,train,weights,.venv}. Run it in the container `rocm`.
# A second call continues: prepare and annotate skip finished rows, training resumes from runs/full/last.pt.
# Training saves and stops 5 min before the time in deadline.json.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
python -m doosha.prepare --inputs train-full.jsonl --split train --output features-full --config config-full.json --resume --workers 18
for s in validation test; do
  python -m doosha.prepare --inputs $s.jsonl --split $s --output features-full --config config-full.json --resume --workers 18
done
python -m doosha.annotate --features features-full --output annotations-full --dataset-revision p4-full-v1 --config config-full.json --resume
if [ -f runs/full/last.pt ]; then start=(--resume runs/full/last.pt); else start=(--init-from runs/p4/last.pt --new-data); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/full \
  --config config-full.json --steps 300000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
