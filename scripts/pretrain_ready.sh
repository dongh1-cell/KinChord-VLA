#!/usr/bin/env bash
# Run from staged workspace. Source and data must be immutable for the run.
set -euo pipefail
umask 077
D=$1
exec 8>"$D/launch.lock"
flock -n 8
test ! -e "$D/base01"
for attempt in {1..120}; do
    test ! -e "$D/STOP"
    if [[ -s "$D/data/manifest.json" ]] && grep -qx 'DONE 6' "$D/resumecheck.log"; then
        (cd "$D/source"; sha256sum -c SHA256SUMS)
        for f in "$D"/source/route_a/*.py; do cmp "$f" "route_a/${f##*/}"; done
        cmp "$D/source/dynamics.sh" "$D/dynamics.sh"
        nice -n 12 ionice -c3 .venv/bin/python -Bu -m route_a.dyn_profile "$D/data"
        export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/dyn_jax"
        exec bash "$D/dynamics.sh" "$D/base01"
    fi
    sleep 5
done
echo 'Dataset audit or checkpoint rehearsal incomplete' >&2
exit 1
