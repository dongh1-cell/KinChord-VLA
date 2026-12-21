#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1
shift
[[ "$run" =~ ^outputs/[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$run"
exec 8>outputs/verify.lock
flock -n 8 || exit 3
lock=${VLA_EXPERIMENT_LOCK:?Set VLA_EXPERIMENT_LOCK to the shared experiment lock file}
[[ -f "$lock" ]] || { echo 'Missing experiment lock path'; exit 2; }
inode=$(stat -c %i "$lock")
busy() { grep -Eq ":[[:xdigit:]]+:$inode " /proc/locks; }
gpu_procs() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; }
busy && { echo "shared experiment active"; exit 3; }
gpu_procs > "$run/before"
while IFS=, read -r pid mem; do
    [[ -z "$pid" ]] && continue
    grep -aq 'lerobot.async_inference.policy_server' "/proc/$pid/cmdline" || exit 3
done < "$run/before"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
(( free > 26000 )) || exit 3
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.76
export XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax"
export TMPDIR="$PWD/$run" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1
py="${VLA_PYTHON:-python3}"
echo "$(date -Is) $*"
module=$1
shift
nice -n 15 ionice -c 3 "$py" -Bu -m "$module" "$run" "$@" &
child=$!
cleanup() {
    kill "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM INT
while kill -0 "$child" 2>/dev/null; do
    if busy || [[ -e "$run/STOP" ]]; then echo "yield: shared lock or STOP"; exit 3; fi
    snapshot=$(gpu_procs)
    while IFS=, read -r pid mem; do
        [[ -z "$pid" ]] && continue
        if [[ "$pid" == "$child" ]]; then
            echo "$(date +%s) $pid $mem" >> "$run/usage"
        elif ! grep -q "^$pid," "$run/before"; then
            echo "yield: new GPU process"; exit 3
        fi
    done <<< "$snapshot"
    sleep 1
done
trap - EXIT
wait "$child"
