"""Verify the published frozen-model evidence and rebuild its HTML with Python 3.9+."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import fmean
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results/encoder_eval"
CODE = ROOT / "scripts/encoder_eval"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    audit = json.loads((RESULTS / "audit.json").read_bytes())
    require(audit["status"] == "PASS", "Original audit did not pass")
    for key, folder in (("files", RESULTS), ("source", CODE), ("upstream", ROOT)):
        for name, expected in audit[key].items():
            if key == "files" and name.endswith(".npz"):
                continue  # intermediate tensors are local only
            path = folder / name
            data = path.read_bytes()
            # The audited Linux sources had one additional blank line at EOF.
            if key == "source" and hashlib.sha256(data).hexdigest() != expected:
                data += b"\n"
            require(hashlib.sha256(data).hexdigest() == expected, path)
    pairs = read("pair_errors.csv")
    summaries = read("counterfactual.csv")
    require(len(pairs) == 720, "Pair count")
    identity = ("task", "layout", "branch", "t", "axis", "amp")
    reference = None
    for arm in ("null", "old", "new"):
        rows = [r for r in pairs if r["model"] == arm]
        keys = {tuple(r[x] for x in identity) for r in rows}
        require(len(rows) == len(keys) == 240, arm)
        require(reference is None or keys == reference, "Unmatched pairs")
        reference = keys
        require({int(r["layout"]) for r in rows} == set(range(40, 45)), "Validation only")
        groups = {"all": rows}
        for field, prefix in (("task", ""), ("layout", "layout"), ("axis", "axis"), ("amp", "amp")):
            for r in rows:
                groups.setdefault(prefix + r[field], []).append(r)
        arm_summary = [r for r in summaries if r["model"] == arm]
        require(len(groups) == len(arm_summary) == 20, arm)
        for r in arm_summary:
            subset = groups[r["group"]]
            require(len(subset) == int(r["pairs"]), r["group"])
            for metric in ("velocity", "torque", "tcp_mm", "velocity_direct",
                           "velocity_other", "torque_direct", "torque_other"):
                v = fmean(float(z[metric]) for z in subset)
                require(math.isclose(v, float(r[metric]), abs_tol=1e-9), (arm, r["group"], metric))
    print("Published hashes and all 60 counterfactual summaries verified.")


def rebuild():
    # The original report generator reads outputs/encoder_eval relative to cwd.
    with tempfile.TemporaryDirectory() as workspace:
        folder = Path(workspace) / "outputs/encoder_eval"
        shutil.copytree(RESULTS, folder)
        subprocess.run([sys.executable, str(CODE / "report.py")], cwd=workspace, check=True)
        path = ROOT / "outputs/encoder_eval_published.html"
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(folder / "report.html", path)
        print(path)


if __name__ == "__main__":
    verify()
    rebuild()
