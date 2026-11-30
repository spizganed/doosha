#!/bin/bash
# Test run: prepare, align and train the Vocos model on the p04-s2 clips only (voice P4).
# Layout: <root>/src and <root>/train (this folder). Works on Colab (/content)
# and Kaggle (/kaggle/working). A second call continues: finished steps are skipped and training resumes
# from runs/p4/last.pt. MAX_SECONDS caps the training time of one call (default 1.5 h).
set -e
cd "$(dirname "$0")/.."
root=$PWD
pip install -q -e ".[own,prepare,annotate]" > setup.log 2>&1
for i in 1 2 3 4 5; do
  python -c "from huggingface_hub import snapshot_download as d; d('n4ze3m/tiny-voca', allow_patterns=['phonemizer/*'], local_dir='weights'); d('facebook/wav2vec2-lv-60-espeak-cv-ft')" && break
  sleep 20
done
export DIZIONE_DATA=$root/weights/phonemizer DOOSHA_FRONTEND=own
cd train
for s in train validation test; do
  python -m doosha.prepare --inputs $s.jsonl --split $s --output features --config config.json --resume
done
python -m doosha.annotate --features features --output annotations --dataset-revision p4-v1 --config config.json --resume
if [ -f runs/p4/last.pt ]; then start=(--resume runs/p4/last.pt); else start=(); fi
python -m doosha.train --train annotations/train.jsonl --validation annotations/validation.jsonl --output runs/p4 \
  --config config.json --steps ${STEPS:-100000} --gan-start 8000 --max-seconds ${MAX_SECONDS:-5400} --save-every 500 "${start[@]}"
