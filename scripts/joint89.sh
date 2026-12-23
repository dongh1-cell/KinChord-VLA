#!/usr/bin/env bash
# Usage: bash scripts/joint89.sh <run-root> <physics-run> [resume]
# Optional per-run steps.txt keeps the same schedule on resume.
set -euo pipefail
umask 077
root=$1
physics=$2
grep -qx 'PASS 1200' "$root/audit.log"
sha256sum -c "$root/physics.sha256"
test "$(sha256sum "$physics/best.msgpack" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$root/physics.sha256")"
test -f "$root/alicia_m_loads88/index.json"
if [[ ${3:-} = resume ]]; then
    test -s "$root/full/resume.zip"
else
    test ! -e "$root/full/config.json"
fi
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/joint89"
steps=23520
if [[ -f "$root/steps.txt" ]]; then
    steps=$(cat "$root/steps.txt")
    [[ "$steps" =~ ^[1-9][0-9]*$ ]] && (( steps % 1680 == 0 )) || exit 2
fi
exec bash "$(dirname "$0")/kinchord88.sh" "$root/full" --scope full --steps "$steps" --every 3360 \
    --eval-batches 30 --batch 4 --lr 0.00001 --physics "$physics/best.msgpack" \
    --loads "$root/alicia_m_loads88" --torque-weight 0.03
