#!/usr/bin/env bash
# Run in the foreground or under nohup. Re-running resumes this exact protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
run=outputs/action45_s42
mkdir -p "$run"
exec 7>"$run/queue.lock"
flock -n 7 || { echo "queue already running"; exit 3; }
exec >>"$run/queue.log" 2>&1
echo "$$" > "$run/pid"
status() {
    echo "$(date -Is) $*" | tee "$run/queue.status"
}
trap 'status "EXIT $? at $stage"' EXIT
stage=preflight
status "$stage"
[[ ! -e "$run/STOP" ]] || exit 3
python3 -B -m route_a.check_receipt
if [[ -f "$run/code.sha256" ]]; then
    sha256sum --quiet -c "$run/code.sha256"
else
    sha256sum route_a/*.py vendor/openpi/src/openpi/models/*.py scripts/{phase45,pilot_gpu}.sh > "$run/code.tmp"
    mv "$run/code.tmp" "$run/code.sha256"
fi
for arm in A D B C D-off D-swap; do
    if [[ "$arm" == ? && ! -f "$run/$arm/trained.json" ]]; then
        stage="train $arm"
        status "$stage"
        bash scripts/pilot_gpu.sh "$run" route_a.pilot "$arm" --steps 4860 --batch 4 --seed 42 --full
    fi
    if [[ ! -f "$run/eval/$arm/results.json" ]]; then
        stage="eval $arm"
        status "$stage"
        bash scripts/pilot_gpu.sh "$run" route_a.closed_loop "$arm" --scenes 20
    fi
    stage="report $arm"
    status "$stage"
    python3 -B -m route_a.pilot_report "$run"
done
trap - EXIT
status DONE
