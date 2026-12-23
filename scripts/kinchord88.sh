#!/usr/bin/env bash
# Single-node FSDP. Run in a private staged copy of the 8.7 workspace.
set -euo pipefail
umask 077
out=$1
shift
mkdir -p "$out" .cache/tmp .cache/home
exec 9>"$out/train.lock"
flock -n 9 || exit 3
test ! -e "$out/STOP"
test "$(df -Pk "$out" | awk 'END {print $4}')" -gt 125829120
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 83886080
mapfile -t gpu < <(nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '/4090/ && $3>45500 && $4<10 {print $1}')
test "${#gpu[@]}" -eq 4
others() {
    local apps
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits) || return 0
    awk -F', ' -v allowed="${pid:-0}" -v cards="$CUDA_VISIBLE_DEVICES" 'NF==2 && index(cards,$1) && $2!=allowed {found=1} END{exit !found}' <<<"$apps"
}
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${gpu[*]}")"
if others; then echo "GPU busy"; exit 4; fi
export HOME="$PWD/.cache/home" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.82
test -f "$VLA_BASE_PARAMS/_METADATA"
test -f .cache/paligemma_tokenizer.model
date -Is
nice -n 10 ionice -c 3 .venv/bin/python -Bu -m route_a.train88 "$out" "$@" &
pid=$!
echo "$pid" > "$out/pid"
trap 'kill -TERM "$pid" 2>/dev/null || true' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    sleep 6
    if others; then
        echo "GPU contention, yielding"
        kill -TERM "$pid" 2>/dev/null || true
        break
    fi
done
wait "$pid"
