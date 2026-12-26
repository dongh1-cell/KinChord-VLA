#!/usr/bin/env bash
# Software-only replication, all four interventions use the same backend.
set -euo pipefail
umask 077
S=$(realpath -e "$1")
R=$(dirname "$S")
cd "$S/cpu-code"
exec 7>"$S/cpu.lock"
flock -n 7
test ! -e "$S/STOP"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 67108864
test "$(df -Pk "$S" | awk 'END {print $4}')" -gt 67108864
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export HOME="$PWD/.cache/home" TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache/cpu"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax"
mkdir -p "$XDG_CACHE_HOME"
nice -n 19 ionice -c 3 taskset -c 0-15 .venv/bin/python -Bu -m route_a.study93 "$R/fair91/full" "$S/eight-cpu" "$R/fair91/val" --modes raw short24 teacher24 reset24 --only eight &
pid=$!
echo "$(date -Is) CPU PID $pid"
trap 'kill -TERM "$pid" 2>/dev/null || true' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    sleep 6
    if [[ -e "$S/STOP" || "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -lt 33554432 ||
          "$(df -Pk "$S" | awk 'END {print $4}')" -lt 67108864 ||
          "$(awk '{print int($1)}' /proc/loadavg)" -gt 48 ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        echo "$(date -Is) YIELDED"
        exit 4
    fi
done
wait "$pid"
echo "$(date -Is) DONE"
