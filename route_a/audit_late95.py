"""Re-simulate every late95 candidate, then publish the permitted pairs of windows."""
import argparse
import json
from pathlib import Path

import numpy as np

from .late95 import (ANCHORS, PEAKS, ROOT, SOURCE, TASKS, VERSION, WARM, Simulator,
                     commands, digest, future_labels, metrics, offset, parents,
                     protocol, read_arrays, source_table, train_groups, write)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def windows(row):
    # Eligibility is all-or-nothing across the two loads and two directions.
    a = row["supervised_anchors"]
    t = row["peak"]
    if not a:
        return []
    check(row["split"] == "train" and 0 <= row["group"] < 40 and row["accepted"]
          and row["eligible"] and t in PEAKS and a == [t, t+12], "Unsafe anchors")
    check(a[-1]+20 <= 80 and all(k in ANCHORS for k in a), "Bad horizon")
    return [(row["id"], k) for k in a]


def verify(root, r, sim, parent, clean, par, sign, peak):
    name = r["id"] + ".npz"
    check((r["source_id"], r["source_sha"]) == (parent["id"], parent["sha256"]), name)
    for k in ("task", "group", "branch", "prompt", "load_n", "split"):
        check(r[k] == parent[k], (name, k))
    check(r["sign"] == sign and r["peak"] == peak and r["intervention"] == par, name)
    d = read_arrays(root / "episodes" / name, r["sha256"])
    z = read_arrays(root / "loads" / name, r["load_sha256"])
    check(str(z.pop("parent")) == r["sha256"], name)
    u = commands(clean["sent"], par, peak, sign)
    np.testing.assert_array_equal(u[:, 6], clean["sent"][WARM:, 6])
    np.testing.assert_array_equal(d["sent"][WARM:], u)
    np.testing.assert_array_equal(d["frames"], ANCHORS)
    # The Windows and Linux builds can differ by a few float64 ulps in sin/cos.
    np.testing.assert_allclose(d["reference"], clean["reference"], rtol=0., atol=1e-15, equal_nan=False)
    check(all(np.isfinite(x).all() for x in (*d.values(), *z.values())), name)
    for view in ("overview", "wrist_d405"):
        pix = d[view]
        check(pix.shape == (7, 240, 320, 3) and pix.dtype == np.uint8, name)
        check(np.all(np.ptp(pix.reshape(7, -1), axis=1) > 0), "Blank image " + name)
    # Independent run with no renderer. Rebuild the high-frequency ground truth.
    re, score = sim.run(r["group"], r["branch"], mode="replay", replay=u)
    expected = future_labels(re, r["task"])
    for k in ("interval_nm", "dynamics"):
        expected[k] = re.pop(k).astype("f")
    for fields, ref in ((d, re), (z, expected)):
        for k, value in ref.items():
            np.testing.assert_allclose(fields[k], value, rtol=1e-6, atol=1e-7, err_msg=name + k)
    np.testing.assert_allclose(z["interval_nm"], d["torque500"].reshape(-1,25,6).mean(1),
                               rtol=1e-5, atol=3e-6)
    check(score["success"] == r["accepted"], name)
    for k, v in score.items():
        np.testing.assert_allclose(v, r["metrics"][k], atol=1e-6)
    for k, v in metrics(d, clean, par, peak, sign, score).items():
        np.testing.assert_allclose(v, r[k], atol=1e-6)
    for _, t in windows(r):
        at = WARM + t
        check(d["state"][at-33:at+1].shape == (34,7), "History")
        check(d["sent"][at:at+20].shape == (20,7), "Horizon")
        check(z["interval_nm"][at:at+20].shape == (20,6), "Response")
    return tuple(d[k][ANCHORS.index(peak)] for k in ("overview", "wrist_d405"))


def summary(rows):
    return dict(n=len(rows), passed=sum(r["accepted"] for r in rows),
                retained=sum(bool(windows(r)) for r in rows),
                peak_median_mm=float(np.median([r["offset_mm"] for r in rows])),
                peak_range_mm=[float(f(r["offset_mm"] for r in rows)) for f in (min, max)],
                max_tail_mm=max(r["max_tail_mm"] for r in rows))


def audit(root=ROOT, source=SOURCE):
    cfg = json.loads((root/"protocol.json").read_bytes())
    cat = json.loads((root/"manifest.json").read_bytes())
    check(cat["protocol"] == digest(root/"protocol.json") and cfg["version"] == VERSION
          and cfg["generator"] == digest(Path(__file__).with_name("late95.py"))
          and cfg["labels"] == digest(Path(__file__).with_name("teach93.py"))
          and cfg["parent"] == digest(source/"manifest.json") and cfg["simulator"] == protocol(),
          "Inputs changed")
    groups = train_groups(cfg["groups"])
    table = source_table(source)
    rows = {r["id"]: r for r in cat["episodes"]}
    check(len(rows) == len(cat["episodes"]) == len(groups)*64, "Count")
    files = {k + ".npz" for k in rows}
    for k in ("episodes", "loads"):
        check(files == {p.name for p in (root/k).glob("*.npz")}, k)
    plan = []
    same_pixels = [0, 0]
    for task in TASKS:
        sim = Simulator(task, render=False)
        try:
            for g in groups:
                for b in range(4):
                    orig = parents(table, task, g, b)
                    clean = [read_arrays(source/"episodes"/(r["id"]+".npz"), r["sha256"]) for r in orig]
                    for t in PEAKS:
                        par = offset(sim, clean[0], orig[0], t)
                        block, views = [], {}
                        for sign, tag in ((-1, "minus"), (1, "plus")):
                            for p, d in zip(orig, clean, strict=True):
                                r = rows[f'p{t}_{tag}_'+p["id"]]
                                check(r["pair"] == f'p{t}_{tag}_'+p["pair"] and
                                      r["quartet"] == f'p{t}_'+p["pair"], "Pair")
                                views[sign, p["branch"]] = verify(root, r, sim, p, d, par, sign, t)
                                block.append(r)
                        for p in orig:
                            for j, (a, c) in enumerate(zip(views[-1,p["branch"]], views[1,p["branch"]])):
                                same_pixels[j] += int(np.array_equal(a, c))
                        keep = all(r["eligible"] for r in block)
                        for r in block:
                            check(bool(windows(r)) == keep, "Unbalanced quartet")
                            if keep:
                                plan.append(dict(id=r["id"], source_id=r["source_id"],
                                                 anchors=r["supervised_anchors"]))
                print("Verified", task, g, flush=True)
        finally:
            sim.close()
    check(len(plan) and len({r["id"] for r in plan}) == len(plan), "No unique windows")
    stats = {f"{task}_{t}":summary([r for r in rows.values() if r["task"] == task and r["peak"] == t])
             for task in TASKS for t in PEAKS}
    result = dict(version=VERSION, manifest=digest(root/"manifest.json"), audit=digest(Path(__file__)),
                  groups=groups, all=summary(list(rows.values())), strata=stats,
                  pairs=len(plan), windows=len(plan)*2, source_episodes=len({r["source_id"] for r in plan}),
                  opposite_sign_identical_images=same_pixels, split="train")
    write(root/"windows.json", dict(manifest=result["manifest"], pairs=plan))
    result["window_index"] = digest(root/"windows.json")
    write(root/"audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=SOURCE)
    audit(**vars(p.parse_args()))
