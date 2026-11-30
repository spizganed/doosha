#!/bin/bash
# Score the newest checkpoint of a run against the teacher, with variants.
# Usage (in the container, in train/): bash score-step.sh RUN
# Writes samples-<run>-<step>/ and its score.json. Uses 4 CPU cores, so training keeps its speed.
set -e
. ../.venv/bin/activate
export OMP_NUM_THREADS=4 N=${N:-20}
run=$1
cp runs/$run/inference.pt /tmp/score-inf-$run.pt  # a copy: training replaces the file
step=$(python -c "import torch; print(torch.load('/tmp/score-inf-$run.pt', map_location='cpu', weights_only=True)['step'])")
out=samples-$run-$step
taskset -c 16-19 bash samples.sh /tmp/score-inf-$run.pt $run $out
taskset -c 16-19 bash samples.sh /tmp/score-inf-$run.pt $run-pr13 $out --pitch-range 1.3
taskset -c 16-19 python score.py $out/score.json $out
echo "SCORED $step"
