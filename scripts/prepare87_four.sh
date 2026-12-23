#!/usr/bin/env bash
# One-time preparation inside the private four-GPU staging directory.
set -euo pipefail
umask 077
cd "$HOME/KinChord-VLA/phase87"
exec 8>stage/prepare.lock
flock -n 8 || exit 3
exec >>stage/prepare.log 2>&1
echo "$$" >stage/prepare.pid
trap 'echo "$(date -Is) EXIT $?"' EXIT
date -Is
test ! -e outputs/six87/STOP
test ! -e outputs/six87/code.sha256
(
  cd stage
  sha256sum -c phase87.tar.sha256 refs.tar.sha256
  sha256sum -c <<'SHA'
950924544c5c940b7d40d0c1aff40c5c702b8b592634013415c8a26a543d421e  train87.py
a7d9dd7fdd6ec98acf72390b5e963493356021b4cd97e8436770214666d995ea  parallel87.py
73d6977bd40c4f29d696660ed286d7de18e28760252aac421efa91d998ff362f  phase87_four.sh
SHA
)
if ! test -f route_a/parallel87.py; then
  tar xf stage/phase87.tar
  tar xf stage/refs.tar
  cp stage/train87.py stage/parallel87.py route_a/
  cp stage/phase87_four.sh scripts/
fi
cmp stage/train87.py route_a/train87.py
cmp stage/parallel87.py route_a/parallel87.py
cmp stage/phase87_four.sh scripts/phase87_four.sh
bash -n scripts/phase87_four.sh
.venv/bin/python -m py_compile route_a/*.py
for pass in 1 2 3; do
  for name in wheels ranges; do
    if grep -qx DONE "stage/$name.log"; then continue; fi
    pid=$(cat "stage/$name.pid")
    if ! test -e "/proc/$pid/cmdline" || ! grep -aq "stage/$name.py" "/proc/$pid/cmdline"; then
      echo "resuming $name"
      .venv/bin/python -u "stage/$name.py" >>"stage/$name.log" 2>&1 &
      echo $! >"stage/$name.pid"
    fi
  done
  while :; do
    test ! -e outputs/six87/STOP
    running=0
    for name in wheels ranges; do
      pid=$(cat "stage/$name.pid")
      if test -e "/proc/$pid/cmdline" && grep -aq "stage/$name.py" "/proc/$pid/cmdline"; then running=1; fi
    done
    if (( ! running )); then break; fi
    sleep 15
  done
  if grep -qx DONE stage/wheels.log && grep -qx DONE stage/ranges.log; then break; fi
done
grep -qx DONE stage/wheels.log
grep -qx DONE stage/ranges.log
echo "250d0ad0f6540a5e4bdd70442d6864cef729724f2d23e2dd2cc669563a668d70  weights/pi05_base/params/_METADATA" | sha256sum -c -
.venv/bin/python -m pip install --no-index --find-links=stage/wheels -r stage/pins.txt
.venv/bin/python -m pip check
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD"
JAX_PLATFORMS=cpu .venv/bin/python -Bu -m route_a.train87 outputs/six87 --plan-only >stage/plan.json
.venv/bin/python -c 'import json; assert json.load(open("stage/plan.json"))==json.load(open("outputs/ready87/plan.json"))'
echo "$(date -Is) launching"
exec bash scripts/phase87_four.sh
