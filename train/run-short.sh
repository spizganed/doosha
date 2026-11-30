#!/bin/bash
# Branch of the deep run with 2 short windows in the STFT loss (64:16 and 128:32 samples, shorter
# than a pitch period). Starts from runs/deep/last.pt; a second call resumes from runs/short/last.pt.
# Why: the student has steady noise above 6 kHz where the teacher pulses with the voice.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ -f runs/short/last.pt ]; then start=(--resume runs/short/last.pt); else start=(--init-from runs/deep/last.pt); fi
python -m doosha.train --train annotations-full/train.jsonl --validation annotations-full/validation.jsonl --output runs/short \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --stft-resolutions 512:128,1024:256,2048:512,64:16,128:32 --deadline-file deadline.json "${start[@]}"
echo EXIT 0
