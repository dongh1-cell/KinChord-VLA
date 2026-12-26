#!/usr/bin/env bash
# Run only in the isolated copy under the experiment directory.
set -euo pipefail
umask 077
S=$(realpath -e "$1")
R=$(dirname "$S")
cd "$S/code"
exec 7>"$S/queue.lock"
flock -n 7
test ! -e "$S/STOP"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 VLA_BASE_PARAMS="$PWD/weights/pi05_base/params" MUJOCO_GL=egl
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.78
test -s "$VLA_BASE_PARAMS/_METADATA"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 72000000
declare -a jobs=()
stop_own() {
    local p
    for p in "${jobs[@]}"; do
        if [[ "$(ps -p "$p" -o ppid= | xargs)" == "$$" ]]; then
            kill -TERM "$p" 2>/dev/null || true
        fi
    done
}
trap 'stop_own' EXIT
trap 'exit 4' TERM INT
check_idle() {
    local apps
    test ! -e "$S/STOP" || return 1
    [[ "$(df -Pk "$S" | awk 'END {print $4}')" -gt 67108864 ]] || return 1
    apps=$(timeout 6 nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>&1) || return 1
    [[ "$(timeout 6 nvidia-smi --query-gpu=uuid --format=csv,noheader 2>&1 | grep -c '^GPU-')" == 4 ]] || return 1
    while read -r p; do
        [[ -z "$p" || " ${jobs[*]} " == *" $p "* ]] || return 1
    done <<<"$apps"
}
guard() {
    if ! check_idle; then echo "$(date -Is) YIELDED"; exit 4; fi
}
guard
mapfile -t ids < <(nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits |
    awk -F', ' '/4090/ && $3>45500 && $4<10 {print $1}')
[[ ${#ids[@]} == 4 ]] || { echo YIELDED; exit 4; }
run() {
    local tag=$1 gpu=$2 model=$3 val=$4
    shift 4
    if [[ -s "$S/$tag/results.json" ]]; then return; fi
    guard
    export CUDA_VISIBLE_DEVICES="${ids[gpu]}" MUJOCO_EGL_DEVICE_ID="$gpu"
    export HOME="$PWD/.cache/home" TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache/$tag"
    export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
    mkdir -p "$XDG_CACHE_HOME" "$S/$tag"
    nice -n 15 ionice -c 3 .venv/bin/python -Bu -m route_a.study93 "$R/$model/full" "$S/$tag" "$R/$model/$val" --modes "$@" 7>&- >>"$S/$tag.log" 2>&1 &
    jobs+=("$!")
    echo "$(date -Is) $tag $!"
}
run history 0 fair91 val teacher24 short24 reset24 raw
for tag in base command response; do
    for _ in {1..3}; do sleep 4; guard; done
    case "$tag" in
       base) run base 1 pi05base01 val89 raw servo reset24 ;;
       command) run command 2 fair91 val command servo ;;
       response) run response 3 fair91 val response ;;
    esac
done
while [[ -n "$(jobs -pr)" ]]; do sleep 4; guard; done
for tag in history base command response; do
   test -s "$S/$tag/results.json" || { echo "FAILED $tag"; exit 1; }
done
echo "$(date -Is) DONE"
