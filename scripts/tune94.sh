#!/usr/bin/env bash
# Persistent bootstrap. "check" never touches CUDA. Only "launch" or "run" trains.
set -euo pipefail
umask 077
ulimit -c 0
q=$(cd -- "$(dirname -- "$0")" && pwd -P)
mode=${1:-check}
cards=${2:-4}
groups=${3:-ABC}
case "$cards" in 3|4) ;; *) exit 2 ;; esac
case "$groups" in ABC|DEF|A|B|C|D|E|F) ;; *) exit 2 ;; esac
case "$mode" in
    status)
        if [[ -s "$q/state.json" ]]; then cat "$q/state.json"; fi
        for file in "$q"/run[34]/[A-F]/full/status.json; do
            if [[ -f "$file" ]]; then echo "$file"; cat "$file"; fi
        done
        exit 0 ;;
    check|probe|launch|run) ;;
    *) echo "usage: bash tune94.sh check|probe|launch|status [4|3] [ABC|DEF|A..F]"; exit 2 ;;
esac
[[ ! -e "$q/STOP" ]] || { echo 'STOP is set'; exit 4; }
if [[ "$mode" == launch ]]; then
    # Never auto-start after a reboot. A human selects a device profile and cohort.
    exec 8>"$q/lock"
    flock -n 8 || { echo 'Queue is active'; exit 4; }
    nohup bash "$q/tune94.sh" run "$cards" "$groups" </dev/null >>"$q/launch.log" 2>&1 &
    echo "Supervisor PID $!; see $q/launch.log"
    exit 0
fi
if [[ "$mode" != run || ! -e /proc/$$/fd/8 || "$(readlink /proc/$$/fd/8)" != "$q/lock" ]]; then
    exec 8>"$q/lock"
fi
flock -n 8 || { echo 'Queue is active'; exit 4; }
src=$(realpath -e "$q/environment")
python="$src/.venv/bin/python"
test -x "$python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH KINCHORD_PAUSE_AT MUJOCO_GL MUJOCO_EGL_DEVICE_ID
echo "$(date -Is) $mode cards=$cards groups=$groups"
work=$(nice -n 15 ionice -c 3 "$python" -B "$q/stage94.py" "$q" "$src/.venv")
cd "$work"
export HOME="$work/.cache/home" TMPDIR="$work/.cache/tmp" XDG_CACHE_HOME="$work/.cache"
export JAX_COMPILATION_CACHE_DIR="$work/.cache/jax" CUDA_CACHE_PATH="$work/.cache/cuda"
export PYTHONPATH="$work/vendor/openpi/src:$work:$src/stage/crclib"
export VLA_BASE_PARAMS="$work/weights/pi05_base/params"
# CPU preflight checks the deployed data and abstract gradients of the full models.
# Each training and evaluation child receives its own GPU mask in runtime94.
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
nice -n 16 ionice -c 3 taskset -c 0-7 "$python" -Bu -m route_a.preflight94 "$q"
if [[ "$mode" == check ]]; then exit 0; fi
args=("$q" "$cards" "$groups")
if [[ "$mode" == probe ]]; then args+=(--probe); fi
exec "$python" -Bu -m route_a.runtime94 "${args[@]}"
