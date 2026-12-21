"""Aggregate complete arms and paired differences without mixing failures into success-only comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median

ARMS = ("A", "D", "B", "C", "D-off", "D-swap")
METRICS = ["steps", "target_xy_dist_m", "clipped"] + [
    name+"_"+stat for name in ("feedback", "command", "jerk8", "jerk20", "jerk40")
    for stat in ("p95", "boundary", "inside")]


def describe(rows):
    summary = dict(n=len(rows), success=sum(row["success"] for row in rows),
                   lifted=sum(row["lifted"] for row in rows))
    summary["rate"] = summary["success"]/len(rows)
    summary["medians"] = {key:median(r[key] for r in rows) for key in METRICS}
    return summary


def paired(base, other):
    if set(base) != set(other):
        raise ValueError("Different evaluation seeds")
    wins = losses = 0
    common = []
    for k, ref in base.items():
        trial = other[k]
        wins += trial["success"] and not ref["success"]
        losses += ref["success"] and not trial["success"]
        if trial["success"] and ref["success"]:
            common.append((ref,trial))
    change = {key:median(b[key]-a[key] for a,b in common) for key in METRICS} if common else None
    return dict(additional_success=wins, lost_success=losses, common_success=len(common),
                paired_median_delta=change)


def report(run, scenes):
    data, scores, configs = {}, {}, []
    for arm in ARMS:
        path = run/"eval"/arm/"results.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        cfg = json.loads((run/arm[0]/"config.json").read_text())
        receipt = json.loads((run/arm[0]/"trained.json").read_text())
        configs.append({k:cfg[k] for k in ("batch","steps","seed","dataset","base","initial_lora","vlm_frozen")})
        if configs[-1] != configs[0] or not cfg["vlm_frozen"]:
            raise ValueError("Unmatched training protocols")
        if any(r["arm"] != arm or r["weights"] != receipt["sha256"] for r in rows):
            raise ValueError("Mismatched evaluation")
        data[arm] = {r["scene"]:r for r in rows}
        if len(data[arm]) != scenes*2 or len(rows) != scenes*2:
            raise ValueError("Incomplete or duplicated episodes")
        scores[arm] = receipt["validation"]

    output = dict(protocol=configs[0], validation=scores, complete=len(data)==len(ARMS), tasks={})
    for task in ("static","moving","all"):
        groups = {arm:{k:r for k,r in rows.items() if task=="all" or r["task"]==task}
                  for arm,rows in data.items()}
        arms = {arm:describe(list(rows.values())) for arm,rows in groups.items()}
        comparisons = {}
        for ref, other in (("A","D"),("A","B"),("A","C"),("B","D"),("C","D"),
                           ("D-off","D"),("D-swap","D")):
            if ref in groups and other in groups:
                comparisons[f"{other}_minus_{ref}"] = paired(groups[ref], groups[other])
        output["tasks"][task] = dict(arms=arms, comparisons=comparisons)
        print(task, {k:f"{v['success']}/{v['n']}" for k,v in arms.items()})
    tmp = run/"summary.json.tmp"
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    tmp.replace(run/"summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--scenes", type=int, default=20)
    args = parser.parse_args()
    report(args.run, args.scenes)
