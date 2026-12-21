#!/usr/bin/env bash
# Run from the independent VLA checkout. All heavy operations stay on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${VLA_PYTHON:-python3}"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD:${VLA_INGEST_SRC:-$PWD/vendor/thesis/src}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME="$PWD/.cache"
export MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=true
mkdir -p outputs
run=$(mktemp -d "$PWD/outputs/phase3-XXXXXX")
echo "$run"
export TMPDIR="$run"
cpu=(nice -n 18 ionice -c 3 taskset -c "${VLA_CPUSET:-0-3}" "$py" -Bu -m)
name="${2:-alicia_v1}"
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
dest="datasets/$name"
case "${1:-audit}" in
  build)
    "${cpu[@]}" route_a.build_dataset --out "$dest" ;;
  audit) ;;
  *) echo "usage: bash scripts/phase3.sh [audit|build] [dataset_name]" >&2; exit 2 ;;
esac
"${cpu[@]}" route_a.audit_dataset "$dest" --out "$run/phase3.json"
echo "PASS $run/phase3.json"
