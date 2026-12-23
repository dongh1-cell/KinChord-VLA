#!/usr/bin/env bash
# Isolated four-card queue. Each GPU runs one complete matched cell at a time.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
run=outputs/six87
test -d stage
mkdir -p "$run" .cache/tmp
exec 7>"$run/queue.lock"
flock -n 7 || exit 3
exec >>"$run/queue.log" 2>&1
echo "$$" > "$run/pid"
status() { echo "$(date -Is) $*" | tee "$run/queue.status"; }
trap 'status "EXIT $?"' EXIT
status preflight
test ! -e "$run/STOP"
export VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
test -f "$VLA_BASE_PARAMS/_METADATA"
test -f .cache/paligemma_tokenizer.model
test -d .cache/alicia
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.74
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1
if test -f "$run/code.sha256"; then
    sha256sum --quiet -c "$run/code.sha256"
else
    sha256sum route_a/*.py vendor/openpi/src/openpi/{models,shared}/*.py scripts/phase87_four.sh \
        datasets/alicia_m_9{a,b}/{manifest,protocol,side/index}.json datasets/alicia_m_9b/audit.json \
        outputs/ready87/plan.json datasets/{alicia_v1,m1_reference}/norm_stats.json datasets/alicia_v1/manifest.json \
        outputs/action45_s42/D/{weights.npz,trained.json,config.json} \
        outputs/fusion86/M1_850{1,2,3}/{weights.npz,trained.json} > "$run/code.tmp"
    mv "$run/code.tmp" "$run/code.sha256"
fi
status scheduling
nice -n 10 .venv/bin/python -Bu -m route_a.parallel87 "$run" "$@"
trap - EXIT
status DONE
