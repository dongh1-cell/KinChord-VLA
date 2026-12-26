"""Compare the two F endpoints by rollout ID. All deltas are new minus old."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

TASKS = ("eight", "brake", "push", "drawer", "wipe", "insert")
START = {"val": 40, "test": 45}
JERK = ("feedback_boundary", "command_boundary", "jerk40_boundary")
EXTRA = ("arrival_mm", "settle_ms", "overshoot_mm", "disengaged", "goal_mm", "rmse_mm",
         "jam", "coverage", "actual_torque_mae_nm", "actual_velocity_mae",
         "acceleration_mae", "contact_brier")


def cohort(folder, part, step, seed):
    path = folder / "results.json"
    rows = json.loads(path.read_bytes())
    ids = {f"{t}_{g}_{b}" for t in TASKS for g in range(START[part], START[part] + 5)
           for b in range(8)}
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError(f"{path}: missing, duplicated or unexpected rollout")
    weights = rows[0]["weights"]
    if not isinstance(weights, str) or not weights:
        raise ValueError(f"{path}: missing checkpoint digest")
    for r in rows:
        if (r["id"] != f"{r['task']}_{r['group']}_{r['branch']}"
                or type(r["group"]) is not int or type(r["branch"]) is not int
                or r["mode"] != "intact" or r["weights"] != weights
                or r["step"] != step or r["rollout_seed"] != seed
                or not isinstance(r["success"], bool)
                or not all(math.isfinite(r[k]) for k in (*JERK, "clipped"))):
            raise ValueError(f"{path}: invalid endpoint or metrics for {r['id']}")
    protocol = folder / "protocol.json"
    receipt = None
    if protocol.exists():
        p = json.loads(protocol.read_bytes())
        expected = dict(mode="intact", rollout_seed=seed, partition=part, weights=weights,
                        dataset="smooth93", paired_noise=True, mujoco="2.3.7")
        if any(p.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{protocol}: incompatible evaluation")
        receipt = (p["evaluator"], p["config"])
    return {r["id"]: r for r in rows}, weights, receipt


def summary(rows):
    keys = [*JERK, "clipped"] + [k for k in EXTRA if all(k in r for r in rows.values())]
    successes = sum(r["success"] for r in rows.values())
    both = sum(r["branch"] < 4 and r["success"] and
               rows[f"{r['task']}_{r['group']}_{r['branch'] + 4}"]["success"]
               for r in rows.values())
    return dict(n=len(rows), success=successes, success_rate=successes / len(rows),
                both_loads_succeeded=both,
                means={k: mean(r[k] for r in rows.values()) for k in keys})


def compare(old, new):
    if old.keys() != new.keys():
        raise ValueError("Scene mismatch")
    common = [k for k in old if old[k]["success"] and new[k]["success"]]
    gained = sum(not old[k]["success"] and new[k]["success"] for k in old)
    lost = sum(old[k]["success"] and not new[k]["success"] for k in old)

    def delta(ids):
        return {m: mean(new[k][m] - old[k][m] for k in ids) for m in JERK} if ids else None

    return dict(gained=gained, lost=lost, delta_pp=100 * (gained - lost) / len(old),
                delta_all=delta(old), common_success=len(common), delta_common=delta(common))


def report(root, step=34560, seed=8801):
    result = dict(group="F", step=step, seed=seed, weights={}, direction="new - old")
    receipts = {}
    for part in START:
        entry = result[part] = {"old": {}, "new": {}, "vs_old": {}}
        arms = {}
        for arm in ("old", "new"):
            rows, sha, receipt = cohort(root / "runs" / arm / part, part, step, seed)
            if result["weights"].setdefault(arm, sha) != sha or receipts.setdefault(arm, receipt) != receipt:
                raise ValueError(f"{arm}: val and test use different checkpoints or protocols")
            arms[arm] = rows
        for task in ("all", *TASKS):
            pair = {}
            for arm, rows in arms.items():
                pair[arm] = {k: r for k, r in rows.items() if task == "all" or r["task"] == task}
                entry[arm][task] = summary(pair[arm])
            entry["vs_old"][task] = compare(**pair)
    if len(set(result["weights"].values())) != 2:
        raise ValueError("Both arms use the same checkpoint")
    if len({r[0] if r else None for r in receipts.values()}) != 1:
        raise ValueError("Missing or different evaluation protocols across arms")
    result["protocols_verified"] = receipts["old"] is not None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--step", type=int, default=34560)
    parser.add_argument("--seed", type=int, default=8801)
    args = parser.parse_args()
    result = report(**vars(args))
    out = args.root / "logs/paired98.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(out)
