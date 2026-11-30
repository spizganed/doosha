#!/bin/bash
# Data for the v3 branches, in the container `rocm`: the 30,580 old clips and the new assistant clips.
# Before it: clone the assistant lines with the teacher, one process per part, no training at the same time:
#   . .venv-qwen/bin/activate; python3 clone.py 16 data/assistant-K.jsonl train/gen-K   (K = 0 to 3)
# 1. Prepare the old clips (18 processes; flac/ holds all clips).
# 2. Filter the new clips (Whisper WER, speech rate), prepare them, merge both into features-v2/
#    with hard links, and annotate. A second call skips what is done.
set -e
cd "$(dirname "$0")/.."
export DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
# One math thread per prepare worker: 18 workers with many threads each oversubscribe the 20 cores.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
. .venv/bin/activate
cd train
# Compile librosa's numba code in one process first. 18 workers that compile at once write
# the cache at the same time, and a cache cut off half-way makes every later import hang or crash.
python -c "import numpy as np, librosa; librosa.pyin(np.random.randn(24000).astype(np.float32), fmin=50, fmax=600, sr=24000)"
# The training lists name flac/<id>.flac inside train/; the clips are in ../flac/.
python -c "
import os
from pathlib import Path
Path('flac').mkdir(exist_ok=True)
for f in Path('../flac').glob('*.flac'):
    (Path('flac') / f.name).exists() or os.link(f, Path('flac') / f.name)"
python -m doosha.prepare --inputs train-full.jsonl --split train --output features-full --config config-deep.json --resume --workers 18
for s in validation test; do
  python -m doosha.prepare --inputs $s.jsonl --split $s --output features-full --config config-deep.json --resume --workers 18
done
# train-assistant.jsonl and its clips in flac/ are kept from the first run; then no teacher is needed.
if [ ! -f train-assistant.jsonl ]; then
  for k in 0 1 2 3; do
    have=$(cut -d'"' -f4 gen-$k/meta.jsonl | sort -u | wc -l); want=$(grep -c "" ../data/assistant-$k.jsonl)
    [ "$have" -eq "$want" ] || { echo "gen-$k has $have of $want clips: run clone.py first"; exit 1; }
  done
  # One meta line per clip (two teacher runs on one part can both append a line).
  python -c "
import json
for k in range(4):
    rows = {json.loads(l)['id']: l for l in open(f'gen-{k}/meta.jsonl')}
    open(f'gen-{k}/meta.jsonl', 'w').write(''.join(rows.values()))"
  python filter.py train-assistant.jsonl gen-0 gen-1 gen-2 gen-3
fi
python -m doosha.prepare --inputs train-assistant.jsonl --split train --output features-assistant --config config-deep.json --resume --workers 18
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
python -m doosha.annotate --features features-v2 --output annotations-v2 --dataset-revision p4-assistant-v2 --config config-deep.json --resume
echo DATA-DONE
