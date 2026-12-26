#!/usr/bin/env bash
# Resume only unfinished history scenes on a specified healthy idle GPU.
set -euo pipefail
umask 077
S=$(realpath -e "$1")
R=$(dirname "$S")
card=$2
[[ "$card" =~ ^[1-3]$ ]]
cd "$S/code"
exec 7>"$S/queue.lock"
flock -n 7
test ! -f "$S/history/results.json"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 33554432
check() {
    local r a
    [[ ! -e "$S/STOP" ]] || return 1
    [[ "$(df -Pk "$S" | awk 'END {print $4}')" -gt 67108864 ]] || return 1
    r=$(timeout 6 nvidia-smi -i "$card" --query-gpu=uuid,temperature.gpu --format=csv,noheader,nounits 2>&1) || return 1
    [[ "${r%,*}" == "$uuid" && "${r##* }" =~ ^[0-9]+$ && "${r##* }" -lt 85 ]] || return 1
    for other in 1 2 3; do
        a=$(timeout 6 nvidia-smi -i "$other" --query-compute-apps=pid --format=csv,noheader,nounits 2>&1) || return 1
        [[ -z "$a" || "$a" == "${pid:-0}" ]] || return 1
    done
}
uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]]
[[ "$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 45500 ]]
check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="$uuid" MUJOCO_EGL_DEVICE_ID="$card" MUJOCO_GL=egl HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.78
export HOME="$PWD/.cache/home" TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache/history"
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
nice -n 15 ionice -c 3 .venv/bin/python -Bu -m route_a.study93 "$R/fair91/full" "$S/history" "$R/fair91/val" --modes teacher24 short24 reset24 raw &
pid=$!
echo "$(date -Is) GPU $card PID $pid"
trap 'kill -TERM "$pid" 2>/dev/null || true' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    sleep 4
    if ! check; then
        echo "$(date -Is) YIELDED"
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        exit 4
    fi
done
wait "$pid"
test -s "$S/history/results.json"
echo "$(date -Is) DONE"
