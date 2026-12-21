#!/usr/bin/env bash
# Read-only verification. Yield to the shared experiment lock.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
py="${VLA_PYTHON:-python3}"
lock=${VLA_EXPERIMENT_LOCK:?Set VLA_EXPERIMENT_LOCK to the shared experiment lock file}
upstream=${VLA_UPSTREAM_PI0:?Set VLA_UPSTREAM_PI0 to the unmodified OpenPI pi0.py}
mkdir -p outputs
[[ -f $lock ]] || { echo 'Missing experiment lock path'; exit 2; }
run=$(mktemp -d "$root/outputs/verification-XXXXXX")
echo "$run"
exec 8>"$root/outputs/verify.lock"
flock -n 8 || exit 2
export PYTHONPATH="$root/vendor/openpi/src:$root" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.62
export XDG_CACHE_HOME="$root/.cache" CUDA_CACHE_PATH="$root/.cache/cuda" JAX_COMPILATION_CACHE_DIR="$root/.cache/jax"
export TMPDIR="$run" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
# Read the kernel lock table without reserving the device. Yield to any new GPU job.
inode=$(stat -c %i "$lock")
busy() {
    grep -Eq ":[[:xdigit:]]+:$inode " /proc/locks
}
busy && { echo "shared experiment active"; exit 3; }
gpu_procs() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; }
gpu_procs > "$run/before"
while IFS=, read -r pid mem; do
    [[ -z "$pid" ]] && continue
    grep -aq 'lerobot.async_inference.policy_server' "/proc/$pid/cmdline" || exit 3
done < "$run/before"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
((free > 26000)) || exit 3
echo "starting with $free MiB free"
nice -n 15 ionice -c 3 "$py" -Bu -m route_a.verify_full \
    --params "${VLA_BASE_PARAMS:-weights/pi05_base/params}" --upstream "$upstream" \
    --demo outputs/expert_41006.npz --audit tests/synthetic_stats.json --out "$run/result.json" > "$run/run.log" 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true' EXIT
while kill -0 "$child" 2>/dev/null; do
    busy && { echo 'yielding to shared experiment'; exit 3; }
    snapshot=$(gpu_procs)
    while IFS=, read -r pid mem; do
        [[ -z "$pid" ]] && continue
        if [[ "$pid" == "$child" ]]; then
            echo "$(date +%s) $mem" >> "$run/usage"
        elif ! grep -q "^$pid," "$run/before"; then
            echo "yielding to new GPU process"; exit 3
        fi
    done <<< "$snapshot"
    sleep 1
done
trap - EXIT
rc=0
wait "$child" || rc=$?
tail -12 "$run/run.log"
if [[ -f "$run/usage" ]]; then awk '$2>m{m=$2} END{print "Peak MiB",m}' "$run/usage"; fi
gpu_procs > "$run/after"
exit "$rc"
