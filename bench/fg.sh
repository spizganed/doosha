#!/bin/bash
# Runs bench.py only while Android keeps mtty in the top-app cpuset (all 8 cores).
# A run that loses the foreground is stopped and done again.
# Usage: fg.sh "engine threads" ...
cd "$(dirname "$0")"
P=/root/projects/doosha/bench-venv/bin/python
for job in "$@"; do
  set -- $job
  while :; do
    until [ "$(cat /proc/self/cpuset)" = /top-app ]; do sleep 3; done
    taskset -c 4-7 $P bench.py $1 --threads $2 > out-$1-$2.log 2>&1 &
    pid=$!
    lost=0
    while kill -0 $pid 2>/dev/null; do
      [ "$(cat /proc/$pid/cpuset 2>/dev/null || echo /top-app)" = /top-app ] || { lost=1; kill $pid; }
      sleep 1
    done
    wait $pid
    [ $lost = 0 ] && grep -q '^{' out-$1-$2.log && break
    echo "$1 t$2: lost foreground, again"
  done
  grep -h '^{' out-$1-$2.log
done
