#!/usr/bin/env bash
# Run in a separate checkout with the verified dataset and Phase 4 outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
run=outputs/prefix678_s42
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
[[ ! -e "$run/STOP" ]] || exit 3
python3 -B -m route_a.check_receipt
if [[ -f "$run/code.sha256" ]]; then
    sha256sum --quiet -c "$run/code.sha256"
else
    sha256sum route_a/*.py vendor/openpi/src/openpi/models/*.py scripts/{phase678,pilot_gpu}.sh \
        outputs/action45_s42/D/{config.json,trained.json,weights.npz} > "$run/code.tmp"
    mv "$run/code.tmp" "$run/code.sha256"
fi
python3 -B - <<'PY'
import json
from pathlib import Path
scores = json.loads(Path("outputs/reserve6/placement.json").read_text())
assert scores["masked_action_max"] <= 1e-5
assert abs(scores["masked"]-scores["baseline"]) <= 1e-5
assert scores["enabled_action_max"] > 1e-5
PY
for arm in V4 V0 V1 V3 V2 V3-off V3-swap; do
    if [[ "$arm" =~ ^V[1-4]$ && ! -f "$run/$arm/trained.json" ]]; then
        stage="train $arm"
        status "$stage"
        steps=2430
        if [[ "$arm" == V4 ]]; then steps=600; fi
        bash scripts/pilot_gpu.sh "$run" route_a.train_prefix "$arm" --steps "$steps"
    fi
    if [[ ! -f "$run/eval/$arm/results.json" ]]; then
        stage="eval $arm"
        status "$stage"
        bash scripts/pilot_gpu.sh "$run" route_a.eval_prefix "$arm" --scenes 20
    fi
    stage="report $arm"
    status "$stage"
    python3 -B -m route_a.prefix_report "$run"
done
trap - EXIT
status DONE
