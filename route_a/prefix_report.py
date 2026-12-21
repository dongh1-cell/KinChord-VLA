"""Summarize fresh scenes with paired comparisons and matched validation scores."""
import argparse
import json
from pathlib import Path

from .pilot_report import describe, paired

ARMS = ("V0","V4","V1","V3","V2","V3-off","V3-swap")
PAIRS = (("V0","V4"),("V0","V1"),("V1","V3"),("V4","V3"),("V2","V3"),
         ("V3-off","V3"),("V3-swap","V3"),("V0","V3"))


def report(run):
    runs, scores = {}, {}
    for arm in ARMS:
        path = run/"eval"/arm/"results.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        folder = Path("outputs/action45_s42/D") if arm=="V0" else run/arm.split("-")[0]
        trained = json.loads((folder/"trained.json").read_text())
        expected = set(range(82300,82320)) | set(range(92400,92420))
        if len(rows)!=40 or {r["scene"] for r in rows} != expected:
            raise ValueError(f"Wrong scenes for {arm}")
        for row in rows:
            task = "static" if row["scene"] < 90000 else "moving"
            if row["arm"]!=arm or row["task"]!=task or row["weights"]!=trained["sha256"]:
                raise ValueError(f"Wrong rollout metadata for {arm}")
        runs[arm] = rows
        if "-" not in arm:
            scores[arm] = trained["validation"]
    summary = dict(validation=scores,complete=len(runs)==len(ARMS),tasks={})
    for task in ("static","moving","all"):
        groups = {a:{r["scene"]:r for r in rows if task=="all" or r["task"]==task}
                  for a,rows in runs.items()}
        arms = {a:describe(list(records.values())) for a,records in groups.items()}
        comparisons = {}
        for base,trial in PAIRS:
            if trial in groups and base in groups:
                comparisons[f"{trial}_minus_{base}"] = paired(groups[base],groups[trial])
        summary["tasks"][task] = dict(arms=arms,comparisons=comparisons)
        print(task,{a:v["success"] for a,v in arms.items()})
    tmp = run/"summary.tmp"
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False))
    tmp.replace(run/"summary.json")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    report(parser.parse_args().run)
