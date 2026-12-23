#!/usr/bin/env bash
# Run from an isolated six-task workspace. Arguments: output root, reference config.
set -euo pipefail
umask 077
root=$1
ref=$2
here=$(dirname "$0")
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/pi05base"
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python - "$ref" <<'PY'
import hashlib, json, pathlib, sys
cfg=json.load(open(sys.argv[1]))
for k,v in dict(scope="full",steps=33600,every=3360,eval_batches=30,seed=8801,
                batch=4,lr=1e-5,devices=4,dataset="six",tiny=False,overfit=False).items():
    if cfg[k]!=v:
        raise ValueError(k)
paths={k:v for k,v in cfg["inputs"].items() if k.startswith("datasets/")}
if len(paths)!=7:
    raise ValueError("Expected seven shared data inputs")
paths["weights/pi05_base/params/_METADATA"]=cfg["base"]
paths["vendor/openpi/src/openpi/models/pi0.py"]=cfg["source"]["pi0.py"]
for path,expected in paths.items():
    if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()!=expected:
        raise ValueError(path)
print("Matched reference budget, metadata and inputs")
PY
if [[ ${3:-} == resume ]]; then
    test -s "$root/full/resume.zip"
else
    test ! -e "$root/full/config.json"
fi
bash "$here/kinchord88.sh" "$root/full" --pi05-base --scope full --steps 33600 --every 3360 \
    --eval-batches 30 --batch 4 --seed 8801 --lr 0.00001 >>"$root/full.log" 2>&1
exec bash "$here/val89.sh" "$root" >>"$root/val89.log" 2>&1
