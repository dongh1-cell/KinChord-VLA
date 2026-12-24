#!/usr/bin/env bash
# One full run, then the same validation and regression scenes as the native pi05 baseline.
set -euo pipefail
umask 077
root=$(realpath -e "$1")
ref=$(realpath -e "$2")
joint=$(realpath -e "$3")
mode=${4:-start}
case "$mode" in check|start|resume|eval) ;; *) exit 2 ;; esac
exec 7>"$root/run.lock"
flock -n 7
test ! -e "$root/STOP"
test ! -e "$root/full/STOP"
unset KINCHORD_PAUSE_AT
export KINCHORD_RESERVE_KIB=67108864
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD" HF_HUB_OFFLINE=1
date -Is
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" .venv/bin/python -B - "$ref" "$joint" "$root" <<'PY'
from pathlib import Path
import json,sys
from route_a.motion_data import digest, write
from route_a.six9 import Six
from route_a.fair91 import FairJoint
from route_a.kinchord import batch

ref,joint,out=map(Path,sys.argv[1:])
def read(p): return json.loads(p.read_bytes())
a,b=[read(p/"full/config.json") for p in (ref,joint)]
expected=dict(scope="full",seed=8801,steps=33600,batch=4,every=3360,lr=1e-5,
              eval_batches=30,devices=4,tiny=False,overfit=False,direct_only=False,dataset="six")
if not a["pi05_base"] or a.get("control_seven") or not b["physics"] or b["torque_weight"]!=.03:
    raise ValueError("Unexpected reference models")
for d in (a,b):
    for k,v in expected.items():
        if d[k]!=v: raise ValueError(k)
    for name,sha in d["inputs"].items():
        if digest(Path(name))!=sha: raise ValueError(name)
    for name in ("route_a/kinchord.py","vendor/openpi/src/openpi/models/pi0.py"):
        if digest(Path(name))!=d["source"][Path(name).name]: raise ValueError(name)
    if digest(Path("weights/pi05_base/params/_METADATA"))!=d["base"]: raise ValueError("base weights")
files=lambda cfg:{k:v for k,v in cfg["inputs"].items() if k.startswith("datasets/")}
if files(a)!=files(b) or len(files(a))!=7: raise ValueError("Mismatched data")
for partition in ("train","val"):
    ds=Six(partition,visual_motion=False)
    order=ds.epoch(8801 if partition=="train" else 998)
    if len(order)!={"train":6720,"val":840}[partition]: raise ValueError("Unexpected schedule")
    for item in order[:6]:
        sample=ds.example(*item)
        if len(sample)!=5 or batch(sample).actions.shape!=(1,20,32): raise ValueError(item)
write(out/"preflight.json",dict(shared=expected, reference_sha=digest(ref/"full/config.json"),
    physics_sha=digest(Path(b["physics"])), action_width=32, flow_dims=32, sampling_dims=32,
    physics_tokens=7, visual_motion=False, shared_files=len(files(a))))
print("Native flow, seven joint tokens, current images only. Matched both references.")
PY
[[ "$mode" != check ]] || exit 0
stage=preflight
record() { echo "$(date -Is) $1 $stage" | tee -a "$root/events.log"; }
trap 'code=$?; if ((code==4)); then record YIELDED; else record "FAILED-$code"; fi; exit "$code"' ERR
if [[ "$mode" != eval ]]; then
    stage=train
    if [[ "$mode" == resume ]]; then
        test -s "$root/full/resume.zip"
        ! grep -q '"stage": "DONE"' "$root/full/status.json" || exit 2
    else
        test ! -e "$root/full"
    fi
    physics=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["physics"])' "$joint/full/config.json")
    loads=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["loads"])' "$joint/full/config.json")
    record START
    bash scripts/guard90.sh "$root" train "$root/full" --fair-joint32 --scope full --steps 33600 \
        --batch 4 --seed 8801 --every 3360 --eval-batches 30 --lr 0.00001 \
        --physics "$physics" --loads "$loads" --torque-weight 0.03 >>"$root/full.log" 2>&1
    grep -q '"stage": "DONE"' "$root/full/status.json"
    record DONE
fi
for stage in val test; do
    if [[ ! -s "$root/$stage/results.json" ]]; then
        sleep 12
        record START
        bash scripts/guard90.sh "$root" eval "$root/$stage" "$root/full" --partition "$stage" \
             --limit 20 --rollout-seed 8801 >>"$root/$stage.log" 2>&1
    fi
    .venv/bin/python -B - "$root" "$ref" "$stage" <<'PY'
import sys,json
from pathlib import Path
from route_a.report90 import read, paired, summarize
from route_a.motion_data import write
root,ref=map(Path,sys.argv[1:3])
split=sys.argv[3]
baseline=ref/"val89" if split=="val" else ref.parent/"overnight90/test_base"
rows=read(root/split,split)
stats=summarize(root/split,split)
protocol=json.loads((root/split/"protocol.json").read_bytes())
if stats["weights"]!=protocol["weights"] or protocol["mode"]!="intact" or stats["seed"]!=8801:
    raise ValueError("Wrong evaluation")
comparison=paired(read(baseline,split),rows)
write(root/(split+"_summary.json"),dict(stats=stats,versus_pi05base01=comparison))
print(split,stats["success"],comparison["delta_pp"])
PY
    record DONE
done
