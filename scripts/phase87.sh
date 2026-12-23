#!/usr/bin/env bash
# Launch explicitly from the isolated phase87 checkout after deployment.
set -euo pipefail
cd "$(dirname "$0")/.."
run=outputs/six87
test "$(basename "$PWD")" = phase87
test -f ../outputs/verify.lock
test outputs/verify.lock -ef ../outputs/verify.lock
test -f "${VLA_EXPERIMENT_LOCK:?missing shared lock}"
test -f "${VLA_BASE_PARAMS:?missing base}/_METADATA"
test -x "${VLA_PYTHON:?missing interpreter}"
test -f .cache/paligemma_tokenizer.model
test -d .cache/alicia
mkdir -p "$run"
exec 7>"$run/queue.lock"
flock -n 7 || exit 3
exec >>"$run/queue.log" 2>&1
echo "$$" > "$run/pid"
status() { echo "$(date -Is) $*" | tee "$run/queue.status"; }
trap 'status "EXIT $?"' EXIT
status preflight
test ! -e "$run/STOP"
if test -f "$run/code.sha256"; then
    sha256sum --quiet -c "$run/code.sha256"
else
    sha256sum route_a/*.py vendor/openpi/src/openpi/{models,shared}/*.py scripts/{phase87,pilot_gpu}.sh \
        datasets/alicia_m_9{a,b}/{manifest,protocol,side/index}.json datasets/alicia_m_9b/audit.json \
        outputs/ready87/plan.json datasets/{alicia_v1,m1_reference}/norm_stats.json datasets/alicia_v1/manifest.json \
        outputs/action45_s42/D/{weights.npz,trained.json,config.json} \
        outputs/fusion86/M1_850{1,2,3}/{weights.npz,trained.json} > "$run/code.tmp"
    mv "$run/code.tmp" "$run/code.sha256"
fi
status six87
bash scripts/pilot_gpu.sh "$run" route_a.train87
trap - EXIT
status DONE
