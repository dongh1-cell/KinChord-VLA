#!/usr/bin/env bash
# Independent KinChord-VLA checkout with shared VLA lock and immutable V1/D inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
run=outputs/fusion86
mkdir -p "$run"
exec 7>"$run/queue.lock"
flock -n 7 || exit 3
exec >>"$run/queue.log" 2>&1
echo "$$" > "$run/pid"
status() {
    echo "$(date -Is) $*" | tee "$run/queue.status"
}
stage=preflight
trap 'status "EXIT $? at $stage"' EXIT
status "$stage"
test ! -e "$run/STOP" || exit 3
test -f datasets/motion85/manifest.json
test -f "$VLA_BASE_PARAMS/_METADATA"
if test -f "$run/code.sha256"; then
    sha256sum --quiet -c "$run/code.sha256"
else
    sha256sum route_a/*.py vendor/openpi/src/openpi/{models,shared}/*.py scripts/{phase86,pilot_gpu}.sh \
      datasets/motion85/manifest.json datasets/alicia_v1/{manifest,norm_stats}.json \
      outputs/action45_s42/D/{trained,config}.json outputs/action45_s42/D/weights.npz \
      outputs/motion85/L1_850{1,2,3}/{weights.npz,trained.json} outputs/motion85/eval/L1_850{1,2,3}/results.json outputs/prefix678_s42/V4/{weights.npz,trained.json} outputs/prefix678_s42/V1/{trained,config}.json outputs/prefix678_s42/V1/weights.npz >"$run/code.tmp"
    mv "$run/code.tmp" "$run/code.sha256"
fi
stage=fusion86
status "$stage"
bash scripts/pilot_gpu.sh "$run" route_a.fusion86
trap - EXIT
status DONE
