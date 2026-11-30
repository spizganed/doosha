#!/bin/bash
# Check a run on the AMD server and copy its state to the phone.
# RUN names the run (default deep): script run-$RUN.sh, log run-$RUN.log, folder runs/$RUN.
# Prints one status line: OK, DONE or FAIL, then the facts. Exit code 0 = OK or DONE, 1 = FAIL.
cd "$(dirname "$0")"
R=/shared-docker/voice/train
RUN=${RUN:-deep}
LOG=run-$RUN.log; [ "$RUN" = full ] && LOG=run.log
mkdir -p runs/$RUN
log=$(timeout 60 ssh amd "tail -c 20000 $R/$LOG" 2>&1) || { echo "FAIL ssh: $log" | tail -3; exit 1; }
alive=$(timeout 30 ssh amd "pgrep -f '[r]un-$RUN.sh' >/dev/null && echo yes || echo no")
step=$(echo "$log" | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*')
last=$(echo "$log" | tail -3)
for f in last.pt inference.pt metrics.jsonl; do
  timeout 600 rsync -a --partial amd:$R/runs/$RUN/$f runs/$RUN/ 2>/dev/null
done
prev=$(cat runs/$RUN/.step.now 2>/dev/null)
echo "$step" > runs/$RUN/.step.now
if echo "$log" | grep -q "Traceback\|^[A-Za-z.]*Error:"; then
  echo "FAIL alive=$alive step=$step"; echo "$log" | grep -A3 "Traceback\|^[A-Za-z.]*Error:" | tail -12; exit 1
fi
if echo "$log" | grep -q "EXIT 0"; then echo "DONE step=$step"; exit 0; fi
if [ "$alive" = no ]; then echo "FAIL not running, step=$step"; echo "$last"; exit 1; fi
if [ -n "$prev" ] && [ -n "$step" ] && [ "$step" -le "$prev" ]; then echo "FAIL step did not go up: $prev -> $step"; echo "$last"; exit 1; fi
echo "OK alive=$alive step=$prev->$step"; echo "$last" | cut -c1-200
