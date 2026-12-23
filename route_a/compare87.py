"""Aggregate matched rollouts, resampling entire layout groups, not individual branches."""
import json
from collections import defaultdict

import numpy as np

from .eval9 import TASKS, scenes, trajectory_id
from .motion_data import SEEDS, write

METHODS = ("M1","mean","attention")
PRIMARY = dict(eight="rmse_mm",brake="arrival_mm",push="goal_mm",drawer="endpoint_mm",
               wipe="coverage",insert="depth_mm")


def paired(rows):
    expected = {trajectory_id(*s) for s in scenes()}
    data = defaultdict(dict)
    for row in rows:
        key = row["method"],row["seed"]
        name = row["id"]
        if name in data[key] or name!=trajectory_id(row["task"],row["group"],row["branch"]):
            raise ValueError("Duplicate or mismatched evaluation")
        data[key][name] = row
    if set(data)!={(m,s) for m in METHODS for s in SEEDS} or any(set(x)!=expected for x in data.values()):
        raise ValueError("Incomplete paired evaluation")
    result = {}
    rng = np.random.default_rng(87)
    draws = rng.integers(0,5,(5000,5))
    for task in (*TASKS,"all"):
        ids = sorted(i for i in expected if task=="all" or i.startswith(task+"_"))
        metrics = ["success","feedback_boundary","command_boundary","jerk40_boundary","clipped"]
        if task!="all":
            metrics.append(PRIMARY[task])
        def values(m,k):
            return np.array([[float(data[m,s][i][k]) for i in ids] for s in SEEDS])
        out = {m:{k:float(values(m,k).mean()) for k in metrics} for m in METHODS}
        for m,ref in [("mean","M1"),("attention","M1"),("attention","mean")]:
            delta = values(m,"success")-values(ref,"success")
            groups = np.array([delta[:,[j for j,i in enumerate(ids) if data[m,SEEDS[0]][i]["group"]==g]].mean()
                               for g in range(45,50)])
            common = (values(m,"success")*values(ref,"success")).astype(bool)
            out[f"{m}_minus_{ref}"] = dict(delta=float(delta.mean()),per_seed=delta.mean(1).tolist(),
                layout_ci95=np.percentile(groups[draws].mean(1),[2.5,97.5]).tolist(),
                common=int(common.sum()),paired_jerk_median={k:float(np.median((values(m,k)-values(ref,k))[common]))
                    if common.any() else None for k in metrics[1:4]})
        result[task] = out
    return dict(complete=True,rollouts=len(rows),groups=result)


def report(run):
    rows = []
    for m in METHODS:
        for seed in SEEDS:
            folder = run/f"{m}_{seed}"
            receipt = json.loads((folder/"trained.json").read_bytes())
            trials = json.loads((folder/"results.json").read_bytes())
            if any(r["method"]!=m or r["seed"]!=seed or r["weights"]!=receipt["sha256"] for r in trials):
                raise ValueError(folder)
            rows.extend(trials)
    write(run/"summary.json",paired(rows))
