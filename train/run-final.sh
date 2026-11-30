#!/bin/bash
# Final run: the anneal model, fine-tuned on the old clips plus the new assistant-style clips
# (train-assistant.jsonl from filter.py), with the texture loss.
# Run it in the container `rocm`. A second call resumes from runs/final/last.pt.
#
# 1. Prepare the new clips into features-assistant/ (prepare refuses changed inputs in an old folder).
# 2. Merge features-full/ and features-assistant/ into features-v2/ with hard links (the data loader
#    refuses files that resolve outside the folder, so no symlinks).
# 3. Annotate features-v2/ into annotations-v2/. The alignment journals of annotations-full/
#    are copied first, so only the new clips are aligned.
# 4. Train from runs/anneal/last.pt with --new-data: learning rate 1e-4 at the branch step,
#    half every 8000 steps (lr = base * 0.5 ** (step / half_life), so base comes from the step).
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
# Quick kernel choice: batches change shape every step, and a full MIOpen search per new shape stalls training.
export MIOPEN_FIND_MODE=FAST
cd train
python -m doosha.prepare --inputs train-assistant.jsonl --split train --output features-assistant --config config-deep.json --resume --workers 8
if [ ! -f features-v2/train.preparation.json ]; then
  rm -rf features-v2 && mkdir -p features-v2/train
  python - <<'P'
import json, os, shutil
from pathlib import Path
out = Path("features-v2")
rows = []
for source in ("features-full", "features-assistant"):
    for line in open(f"{source}/train.jsonl"):
        row = json.loads(line)
        link = out / "train" / Path(row["path"]).name
        if not link.exists():
            os.link(f"{source}/{row['path']}", link)
        rows.append(json.dumps({**row, "path": f"train/{link.name}"}))
(out / "train.jsonl").write_text("\n".join(rows) + "\n")
for split in ("validation", "test"):
    shutil.copy(f"features-full/{split}.jsonl", out)
    shutil.copy(f"features-full/{split}.preparation.json", out)
    (out / split).mkdir(exist_ok=True)
    for f in Path(f"features-full/{split}").iterdir():
        (out / split / f.name).exists() or os.link(f, out / split / f.name)
shutil.copy("features-full/features.json", out)
meta = json.loads(open("features-full/train.preparation.json").read())
meta["merged_from"] = ["features-full", "features-assistant"]
(out / "train.preparation.json").write_text(json.dumps(meta))
print("merged", len(rows), "train rows")
P
fi
if [ ! -d annotations-v2 ]; then
  mkdir -p annotations-v2/raw && cp annotations-full/raw/*.jsonl annotations-v2/raw/ && cp annotations-full/phonemes.jsonl annotations-v2/
fi
python -m doosha.annotate --features features-v2 --output annotations-v2 --dataset-revision p4-assistant-v1 --config config-deep.json --resume
if [ -f runs/final/last.pt ]; then
  start=(--resume runs/final/last.pt)
  base=$(python -c "import json; print(json.load(open('runs/final/recipe.json'))['learning_rate'])")
else
  start=(--init-from runs/anneal/last.pt --new-data)
  step=$(python -c "import torch; print(torch.load('runs/anneal/last.pt', map_location='cpu', weights_only=True)['step'])")
  base=$(python -c "print(1e-4 * 2 ** ($step / 8000))")
fi
python -m doosha.train --train annotations-v2/train.jsonl --validation annotations-v2/validation.jsonl --output runs/final \
  --config config-deep.json --steps 400000 --gan-start 8000 --max-seconds 86400 --save-every 500 \
  --learning-rate "$base" --lr-half-life 8000 --weights '{"texture": 40.0}' \
  --deadline-file deadline.json "${start[@]}"
echo EXIT 0
