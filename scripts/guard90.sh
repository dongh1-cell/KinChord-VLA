#!/usr/bin/env bash
# Guard one private job. Never signal a PID discovered from nvidia-smi.
set -euo pipefail
umask 077
root=$1
kind=$2
job=$3
shift 3
test -d "$root"
test ! -e "$root/STOP"
exec 8>"$root/device.lock"
flock -n 8
mkdir -p "$job" .cache/{tmp,home,cuda}
test ! -e "$job/STOP"
case "$kind" in
    train)
        exec 9>"$job/train.lock"
        flock -n 9
        test "$(df -Pk "$root" | awk 'END {print $4}')" -gt 125829120
        test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 83886080
        args=(route_a.train88 "$job" "$@")
        ;;
    eval)
        test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 33554432
        test "$(df -Pk "$root" | awk 'END {print $4}')" -gt 31457280
        test -s "$1/best.zip"
        grep -q '"stage": "DONE"' "$1/status.json"
        args=(route_a.evaluate88 "$1" "$job" "${@:2}")
        ;;
    *) exit 2 ;;
esac
mapfile -t ids < <(nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits |
    awk -F', ' '/4090/ && $3>45500 && $4<10 {print $1}')
[[ ${#ids[@]} == 4 ]] || { echo "Waiting for four idle 4090s"; exit 4; }
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == "${ids[0]}" ]] || exit 4
idle() {
    local apps
    if [[ -n "${KINCHORD_RESERVE_KIB:-}" ]]; then
        [[ "$(df -Pk "$root" | awk 'END {print $4}')" -gt "$KINCHORD_RESERVE_KIB" ]] || return 1
    fi
    apps=$(timeout 5 nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits) || return 1
    awk -F', ' -v mine="${pid:-0}" 'NF && (NF!=2 || $2!=mine) {exit 1}' <<<"$apps"
}
idle || exit 4
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${ids[*]}")"
if [[ "$kind" == eval ]]; then
    export CUDA_VISIBLE_DEVICES="$uuid" MUJOCO_EGL_DEVICE_ID=0
fi
export HOME="$PWD/.cache/home" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax" HF_HUB_OFFLINE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.82
test -f "$VLA_BASE_PARAMS/_METADATA" && test -f .cache/paligemma_tokenizer.model || exit 2
date -Is
idle || exit 4
nice -n 12 ionice -c 3 .venv/bin/python -Bu -m "${args[@]}" &
pid=$!
echo "$pid" > "$job/pid"
trap 'kill -TERM "$pid" 2>/dev/null || true' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    sleep 4
    if ! idle || [[ -e "$root/STOP" || -e "$job/STOP" ]]; then
        echo "External GPU work, disk reserve, failed probe or STOP. Yielding."
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        exit 4
    fi
done
wait "$pid"
date -Is
