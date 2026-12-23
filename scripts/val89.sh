#!/usr/bin/env bash
# Detached, single-use follow-up. Only evaluate a successful and unlocked training run.
set -euo pipefail
umask 077
root=$1
exec 8>"$root/val89.lock"
flock -n 8
test -s "$root/full/pid"
trainer=$(cat "$root/full/pid")
while kill -0 "$trainer" 2>/dev/null; do
    test ! -e "$root/full/STOP"
    sleep 60
done
exec 9>"$root/full/train.lock"
flock -w 30 9
test ! -e "$root/full/STOP"
grep -q '"stage": "DONE"' "$root/full/status.json"
test -s "$root/full/best.zip"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 33554432
card=$(nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2~/4090/ && $3>45500 && $4<10 {print $1;exit}')
test -n "$card"
uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
busy() {
    local apps
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits) || return 0
    awk -F', ' -v id="$uuid" -v allowed="${pid:-0}" '$1==id && $2!=allowed {found=1} END{exit !found}' <<<"$apps"
}
if busy; then echo 'Card in use'; exit 4; fi
mkdir -p .cache/home .cache/tmp
export CUDA_VISIBLE_DEVICES="$uuid" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$card"
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$PWD/.cache/home"
export TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
date -Is
nice -n 12 ionice -c 3 .venv/bin/python -Bu -m route_a.evaluate88 "$root/full" "$root/val89" --partition val --limit 20 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    sleep 6
    if busy || test -e "$root/full/STOP"; then
        kill -TERM "$pid" 2>/dev/null || true
        break
    fi
done
wait "$pid"
date -Is
