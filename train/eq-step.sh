#!/bin/bash
# Fit the output EQ for the newest checkpoint of a run and score it on the test sentences.
# Usage (in the container, in train/): bash eq-step.sh RUN
# Fits on 30 validation sentences, scores 20 test sentences without and with the EQ.
# Writes runs/RUN/inference-eq.pt and samples-RUN-<step>-eq/score.json. Uses 4 CPU cores.
set -e
. ../.venv/bin/activate
export OMP_NUM_THREADS=4
run=$1
ck=/tmp/eq-inf-$run.pt
cp runs/$run/inference.pt $ck
step=$(python -c "import torch; print(torch.load('$ck', map_location='cpu', weights_only=True)['step'])")
fit=samples-$run-$step-fit
SRC=validation.jsonl N=30 taskset -c 16-19 bash samples.sh $ck $run $fit
python eq.py $fit $run $ck runs/$run/inference-eq.pt
out=samples-$run-$step-eq
N=20 taskset -c 16-19 bash samples.sh $ck $run $out
N=20 taskset -c 16-19 bash samples.sh runs/$run/inference-eq.pt $run-eq $out
taskset -c 16-19 python score.py $out/score.json $out
echo "SCORED $step"
