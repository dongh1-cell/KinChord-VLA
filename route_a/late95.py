"""Paired, train-only recovery at later replans. Offline Alicia-M simulation only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .build92 import ANCHORS, N, WARM, Simulator, pair_checks, protocol, save, scenario, split
from .motion_data import digest, write
from .teach93 import ROOT as SOURCE, future_labels

ROOT = Path("datasets/alicia_m_late95b")
TASKS = ("brake", "eight")
PEAKS = (36, 48)
VERSION = "late95-v2"
PILOT = (0, 11, 22, 33)


def train_groups(groups):
    if not groups or len(set(groups)) != len(groups) or any(
            type(g) is not int or not 0 <= g < 40 or split(g) != "train" for g in groups):
        raise ValueError("Use distinct training layouts 00-39")
    return sorted(groups)


def source_table(source):
    """Check the generator version, assets, original normalization and source split."""
    cfg = json.loads((source / "protocol.json").read_bytes())
    doc = json.loads((source / "manifest.json").read_bytes())
    current = protocol()
    if (cfg.get("version") != "smooth93-v1" or
            any(cfg.get(k) != v for k, v in current.items() if k != "version") or
            doc["protocol"] != digest(source / "protocol.json") or
            doc["load_index"] != digest(source / "loads/index.json")):
        raise ValueError("Source protocol mismatch")
    rows = {r["id"]: r for r in doc["episodes"]}
    if len(rows) != 2400 or len(doc["episodes"]) != len(rows):
        raise ValueError("Missing or repeated source")
    return rows


def read_arrays(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed data: {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def parents(rows, task, g, b):
    train_groups([g])
    if task not in TASKS or b not in range(4):
        raise ValueError("Unexpected branch")
    pair = f"{task}_{g:02}_{b}"
    result = []
    for branch in (b, b + 4):
        key = f"{task}_{g:02}_{branch}"
        r = rows[key]
        spec, load = scenario(task, g, branch)
        if ((r["id"], r["task"], r["group"], r["branch"], r["pair"], r["split"]) !=
                (key, task, g, branch, pair, "train") or r["prompt"] != spec["prompt"]
                or r["load_n"] != load or not r["accepted"]):
            raise ValueError("Invalid parent " + key)
        result.append(r)
    if result[0]["lam"] != result[1]["lam"]:
        raise ValueError("Mismatched smoothing")
    return result


def envelope(peak):
    # Command k produces state k+1. The peak command ends before supervised action peak.
    if peak not in PEAKS:
        raise ValueError(peak)
    x = np.clip(1 - np.abs(np.arange(1, N + 1) - peak) / 8, 0, 1)
    return x**3 * (10 - 15*x + 6*x*x)


def offset(sim, clean, r, peak):
    """Use one damped Cartesian-to-joint map for both loads and both signs."""
    path = clean["reference"]
    b, g = r["branch"], r["group"]
    # During the first hold take the upcoming direction of reversal.
    v = path[50] - path[40] if r["task"] == "brake" else path[peak+1] - path[peak-1]
    along = v / np.linalg.norm(v)
    lateral = bool((g + b + peak // 12) % 2)
    axis = np.array([-along[1], along[0], 0.]) if lateral else along
    target = 1.5 if r["task"] == "brake" and peak == 36 else 6 + 4*((g//2 + b//2) % 2)
    q = mj.MjData(sim.m)
    q.qpos[:] = clean["qpos"][WARM + peak]
    mj.mj_forward(sim.m, q)
    jac = np.zeros((6, sim.m.nv))
    mj.mj_jacSite(sim.m, q, jac[:3], jac[3:], sim.env.site_id)
    j = jac[:, :6]
    delta = j.T @ np.linalg.solve(j @ j.T + .02**2 * np.eye(6), np.r_[axis*target*.001, np.zeros(3)])
    return dict(direction="across" if lateral else "along", target_mm=target,
                axis=axis.tolist(), delta_rad=delta.tolist())


def commands(sent, params, peak, sign):
    if sign not in (-1, 1) or sent.shape != (WARM + N, 7):
        raise ValueError("Invalid sign or command shape")
    u = sent[WARM:].copy()
    u[:, :6] += sign * envelope(peak)[:, None] * np.array(params["delta_rad"])
    return u


def metrics(d, clean, params, peak, sign, result):
    """Measure the realized deviation and require sustained recovery, not one lucky point."""
    at = WARM + peak
    diff = (d["tcp"] - clean["tcp"]) * 1000
    err = np.linalg.norm(diff, axis=1)
    projection = sign * float(diff[at] @ np.array(params["axis"]))
    target = params["target_mm"]
    after = float(err[at+12:].max())
    ok = bool(result["success"] and .75*target <= projection <= err[at] + 1e-8
              and err[at] <= 1.25*target and after <= .5)
    return dict(offset_mm=float(err[at]), projected_mm=projection,
                residual_mm=float(err[at+12]), max_tail_mm=after, eligible=ok)


def sample(sim, clean, r, params, peak, sign):
    u = commands(clean["sent"], params, peak, sign)
    d, score = sim.run(r["group"], r["branch"], mode="replay", replay=u)
    if not all(np.isfinite(x).all() for x in d.values()):
        raise ValueError("Nonfinite rollout")
    np.testing.assert_array_equal(d["sent"][WARM:], u)
    np.testing.assert_array_equal(d["frames"], ANCHORS)
    np.testing.assert_allclose(d["tcp"][:WARM+peak-7], clean["tcp"][:WARM+peak-7], atol=1e-7, rtol=0)
    for k in ("overview", "wrist_d405"):
        if d[k].shape != (len(ANCHORS), 240, 320, 3) or d[k].dtype != np.uint8:
            raise ValueError("Missing camera frames")
    tag = f"p{peak}_{'plus' if sign > 0 else 'minus'}_"
    row = dict(id=tag+r["id"], source_id=r["id"], source_sha=r["sha256"],
               pair=tag+r["pair"], quartet=f'p{peak}_'+r["pair"], split="train",
               group=r["group"], task=r["task"], branch=r["branch"], prompt=r["prompt"],
               load_n=r["load_n"], peak=peak, sign=sign, intervention=params,
               metrics=score, accepted=bool(score["success"]), **metrics(d, clean, params, peak, sign, score))
    return row, d


def store(root, row, d):
    name = row["id"] + ".npz"
    load = future_labels(d, row["task"])
    for k in ("interval_nm", "dynamics"):
        load[k] = d.pop(k).astype("f")
    row["sha256"] = save(root / "episodes" / name, d)
    load["parent"] = np.array(row["sha256"])
    row["load_sha256"] = save(root / "loads" / name, load)


def worker(job):
    root, source, task, pairs = job
    sim = Simulator(task, render=True)
    out = []
    try:
        for rows in pairs:
            clean = [read_arrays(source / "episodes" / (r["id"]+".npz"), r["sha256"]) for r in rows]
            for peak in PEAKS:
                if (root / "STOP").exists():
                    raise RuntimeError("Stopped at quartet boundary")
                params = offset(sim, clean[0], rows[0], peak)
                block = []
                for sign in (-1, 1):
                    pair = [sample(sim, d, r, params, peak, sign) for d, r in zip(clean, rows, strict=True)]
                    pair_checks(pair[0][1], pair[1][1])
                    block.extend(pair)
                keep = all(r["eligible"] for r, _ in block)
                for r, d in block:
                    r["supervised_anchors"] = [peak, peak+12] if keep else []
                    store(root, r, d)
                    out.append(r)
            print(task, rows[0]["id"], "done", flush=True)
    finally:
        sim.close()
    return out


def build(root=ROOT, source=SOURCE, groups=PILOT, workers=2):
    groups = train_groups(groups)
    if workers not in range(1, 5):
        raise ValueError("Expected 1 to 4 workers")
    rows = source_table(source)
    parent_hash = digest(source / "manifest.json")
    jobs = [(root, source, task, [parents(rows, task, g, b) for b in range(4)])
            for task in TASKS for g in groups]
    # Exclusive root. Training queues and parent data are never mutated.
    root.mkdir(parents=True, exist_ok=False)
    for name in ("episodes", "loads"):
        (root / name).mkdir()
    cfg = dict(version=VERSION, parent=parent_hash, groups=groups, peaks=list(PEAKS),
               simulator=protocol(), generator=digest(Path(__file__)),
               labels=digest(Path(__file__).with_name("teach93.py")), split="train",
               hold_mm=1.5, rise_steps=8, return_steps=8, replan_steps=12, horizon=20, max_tail_mm=.5)
    write(root / "protocol.json", cfg)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = [r for block in pool.map(worker, jobs) for r in block]
    samples.sort(key=lambda r: r["id"])
    if (digest(source / "manifest.json") != parent_hash or
            len(samples) != len(set(r["id"] for r in samples)) or len(samples) != 64*len(groups)):
        raise ValueError("Manifest is incomplete or parent changed")
    write(root / "manifest.json", dict(protocol=digest(root / "protocol.json"), episodes=samples))
    print("Generated", len(samples), "pending audit", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--groups", type=int, nargs="+", default=PILOT)
    parser.add_argument("--workers", type=int, default=2)
    build(**vars(parser.parse_args()))
