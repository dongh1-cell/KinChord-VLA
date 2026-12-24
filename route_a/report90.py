"""Paired six-task results. Resample initial conditions, keeping their branches together."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

TASKS = ("eight", "brake", "push", "drawer", "wipe", "insert")


def read(folder, partition):
    rows = json.loads((folder / "results.json").read_bytes())
    first = 40 if partition == "val" else 45
    ids = {f"{t}_{g}_{b}" for t in TASKS for g in range(first, first+5) for b in range(4)}
    if len(rows)!=120 or {r["id"] for r in rows}!=ids:
        raise ValueError(f"Incomplete or wrong partition: {folder}")
    if len({(r["weights"], r["step"], r.get("mode"), r.get("rollout_seed")) for r in rows})!=1:
        raise ValueError("Mixed runs")
    for r in rows:
        if r["id"] != f"{r['task']}_{r['group']}_{r['branch']}" or type(r["success"]) is not bool:
            raise ValueError(r["id"])
    return {r["id"]:r for r in rows}


def summarize(folder, partition):
    a = read(folder, partition)
    row = next(iter(a.values()))
    out = dict(step=row["step"], weights=row["weights"], seed=row.get("rollout_seed",8801),
               success=sum(r["success"] for r in a.values()), clipped=sum(r["clipped"] for r in a.values()))
    out["by_task"] = {t:sum(r["success"] for r in a.values() if r["task"]==t) for t in TASKS}
    for t in ("drawer","wipe","insert"):
        peaks = [r["peak_n"] for r in a.values() if r["task"]==t]
        out[t+"_peak_n"] = dict(mean=mean(peaks), maximum=max(peaks))
    out["insert_jam"] = sum(r["jam"] for r in a.values() if r["task"]=="insert")
    for sign in (0,1):
        push = [r for r in a.values() if r["task"]=="push" and r["branch"]%2==sign]
        out["push_positive" if sign else "push_negative"] = dict(
            success=sum(r["success"] for r in push),goal_mm=mean(r["goal_mm"] for r in push))
    brake = [r for r in a.values() if r["task"]=="brake"]
    out["brake"] = {k:mean(r[k] for r in brake) for k in ("arrival_mm","overshoot_mm","settle_ms")}
    return out


def paired(a, b):
    if set(a)!=set(b):
        raise ValueError("Pairing requires identical scenes")
    counts = Counter((a[i]["success"],b[i]["success"]) for i in a)
    both = [i for i in a if a[i]["success"] and b[i]["success"]]
    groups = np.array([int(b[i]["success"])-int(a[i]["success"]) for i in sorted(a)]).reshape(6,5,4).sum(-1)
    rng = np.random.default_rng(8801)
    boot = sum(rng.choice(row,(20000,5)).sum(1) for row in groups) / 1.2
    jerk = {k:[mean(r[i][k] for i in both) for r in (a,b)]
            for k in ("feedback_boundary","command_boundary","jerk40_boundary")} if both else {}
    return dict(delta_pp=float(groups.sum()/1.2), ci95_pp=np.percentile(boot,[2.5,97.5]).tolist(),
                gained=counts[False,True],lost=counts[True,False],both=len(both),jerk=jerk)


def report(root):
    runs, pairs = {}, {}
    for split in ("val","test"):
        paths = {}
        if split=="val":
            for tag in ("joint02","pi05base01"):
                paths[tag]=root.parent/tag/"val89"
        for p in sorted(root.glob("*/protocol.json")):
            if (p.parent/"results.json").exists() and json.loads(p.read_bytes())["partition"]==split:
                paths[p.parent.name]=p.parent
        for name, folder in paths.items():
            runs[name] = dict(partition=split,**summarize(folder,split))
        for left in paths:
            for right in paths:
                if left >= right or runs[left]["seed"]!=runs[right]["seed"]:
                    continue
                if left not in ("joint02","pi05base01","control7_val","test_base","test_joint") and right not in (
                        "joint02","pi05base01","control7_val","test_base","test_joint") and not left.startswith("roll_base"):
                    continue
                pairs[right+"-minus-"+left] = paired(read(paths[left],split), read(paths[right],split))
    tmp = root/"report.tmp"
    tmp.write_text(json.dumps(dict(runs=runs,pairs=pairs),allow_nan=False,indent=2))
    tmp.replace(root/"report.json")
    for name,r in runs.items():
        print(name, r["success"], r["by_task"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
