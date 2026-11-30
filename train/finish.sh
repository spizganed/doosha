#!/bin/bash
# End of the full run: wait for training to stop (deadline.json), copy the run to the phone,
# make 5 samples from the test sentences and push them to Download/meowTTY/voice-full/.
set -e
cd "$(dirname "$0")"
R=/shared-docker/voice/train
RUN=${RUN:-deep}
for i in $(seq 1 30); do
  timeout 30 ssh amd "pgrep -f '[t]iny_voca.train' >/dev/null" || break
  sleep 30
done
timeout 30 ssh amd "pgrep -f '[t]iny_voca.train' >/dev/null" && { echo "FAIL training still runs after 15 min"; exit 1; }
timeout 600 ssh amd "docker exec -w $R rocm bash -c '. ../.venv/bin/activate; export DIZIONE_DATA=/shared-docker/voice/weights/phonemizer DOOSHA_FRONTEND=own; mkdir -p samples-full; head -5 test.jsonl | python -c \"
import json, subprocess, sys
for i, line in enumerate(sys.stdin):
    t = json.loads(line)[\\\"text\\\"]
    subprocess.run([\\\"python\\\", \\\"-m\\\", \\\"doosha.infer\\\", \\\"--checkpoint\\\", \\\"runs/$RUN/inference.pt\\\", \\\"--voice\\\", \\\"P4\\\", \\\"--text\\\", t, \\\"--output\\\", f\\\"samples-full/{i}.wav\\\"], check=True)
\"'"
mkdir -p runs/$RUN samples-full
timeout 900 rsync -a --partial amd:$R/runs/$RUN/ runs/$RUN/
timeout 300 rsync -a amd:$R/samples-full/ samples-full/
timeout 300 rsync -a amd:$R/run-$RUN.log runs/$RUN/run.log
adb -s emulator-5554 push samples-full/. /sdcard/Download/meowTTY/voice-full/ >/dev/null
step=$(grep -o '"step": [0-9]*' runs/$RUN/metrics.jsonl | tail -1 | grep -o '[0-9]*')
echo "DONE step=$step, samples in Download/meowTTY/voice-full/"
