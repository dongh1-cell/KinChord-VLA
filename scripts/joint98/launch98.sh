#!/bin/bash
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
test -s logs/verified.json
test -s adam98.so
export OMP_WAIT_POLICY=PASSIVE
if ! flock -n logs/queue.lock true; then echo "Queue already active"; exit 1; fi
if ! flock -n logs/run.lock true; then echo "Worker already active"; exit 1; fi
nohup nice -n 8 "$VLA_PYTHON" -Bu queue98.py >>logs/queue.log 2>&1 </dev/null &
echo "queue pid $!"
sleep 3
tail -4 logs/queue.log
