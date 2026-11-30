#!/bin/bash
# Make samples of the first N (default 5) sentences of SRC (default test.jsonl) from a checkpoint and score them against the teacher.
# Usage (in the container, in train/): bash samples.sh CKPT NAME [OUTDIR [INFER ARGS...]]
# Writes OUTDIR/<i>-NAME.wav, OUTDIR/<i>-teacher.flac, OUTDIR/texts.txt. CPU only.
set -e
ck=$1; name=$2; out=${3:-samples-score}; shift 3 2>/dev/null || shift $#
export EXTRA=$(python -c "import json,sys; print(json.dumps(sys.argv[1:]))" "$@")
mkdir -p "$out"
export DIZIONE_DATA=/shared-docker/voice/weights/phonemizer DOOSHA_FRONTEND=own CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
head -${N:-5} ${SRC:-test.jsonl} | python -c "
import json, os, subprocess, shutil, sys
texts = []
for i, line in enumerate(sys.stdin):
    j = json.loads(line); texts.append(j['text'])
    shutil.copy(j['audio'], f'$out/{i}-teacher.flac')
    subprocess.run(['python', '-m', 'doosha.infer', '--checkpoint', '$ck', '--voice', 'P4', '--text', j['text'], '--output', f'$out/{i}-$name.wav'] + json.loads(os.environ['EXTRA']), check=True, stdout=subprocess.DEVNULL)
open('$out/texts.txt', 'w').write('\n'.join(texts) + '\n')
"
