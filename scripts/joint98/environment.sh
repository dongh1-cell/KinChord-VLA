#!/usr/bin/env bash
# Source this file in an isolated run directory populated as described in README.md.
set -eu
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -f route_a/queue94.py || ! -d vendor/openpi/src || ! -d logs ]]; then
    echo "Prepare an isolated joint98 run directory first (see scripts/joint98/README.md)." >&2
    return 1
fi
export VLA_PYTHON="${VLA_PYTHON:-$(command -v python3)}"
export VLA_EXPERIMENT_LOCK="${VLA_EXPERIMENT_LOCK:?Set the absolute path to the existing experiment lock}"
export VLA_RESIDENT_PID="${VLA_RESIDENT_PID:--1}"
if [[ ! -x "$VLA_PYTHON" || "$VLA_EXPERIMENT_LOCK" != /* || ! -f "$VLA_EXPERIMENT_LOCK" ]]; then
    echo "Check VLA_PYTHON and VLA_EXPERIMENT_LOCK." >&2
    return 1
fi
export PATH="$(dirname "$VLA_PYTHON"):$PATH" PYTHONPATH="$PWD:$PWD/vendor/openpi/src"
export VLA_BASE_PARAMS="$PWD/weights/pi05_base/params"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/compile" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 JAX_PLATFORMS=cuda,cpu CUDA_VISIBLE_DEVICES=0
