"""Generate isolated Alicia-M pilot episodes with sparse RGB at decision times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .assets import REV
from .motion_data import digest, write
from .tasks9 import TASKS, WARM, Table, metrics, record, scenario

ROOT = Path("datasets/alicia_m_9a")
ANCHORS = (0, 12, 24, 36, 48, 60, 72)
NORM = "75af8a2543255184f270080df8c575f04800017224290e74b3a0152da5570105"
REFERENCE = Path("datasets/m1_reference/norm_stats.json")
_ENGINE = None


def split(group):
    return ("train" if group < 40 else "val" if group < 45 else "test")


def render(env, renderer, d):
    cameras = {"overview": [], "previous": [], "wrist_d405": []}
    for anchor in ANCHORS:
        for t in ([anchor-4, anchor] if anchor else [0]):
            env.data.qpos[:] = d["qpos"][WARM+t]
            env.cues(t, d["reference"])
            mj.mj_forward(env.model, env.data)
            for view in (["overview"] if t != anchor else ["overview", "wrist_d405"]):
                renderer.update_scene(env.data, camera=view)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                cameras[view if t == anchor else "previous"].append(renderer.render().copy())
            if not anchor:
                cameras["previous"].append(cameras["overview"][0])
    return {k:np.stack(v) for k,v in cameras.items()}


def generate(args):
    global _ENGINE
    root, task, group, branch = args
    name = f"{task}_{group:02}_{branch}"
    path = root/(name+".npz")
    receipt = root/(name+".json")
    if receipt.exists():
        row = json.loads(receipt.read_text())
        if digest(path) != row["sha256"]:
            raise ValueError(name)
        return row
    if _ENGINE is None:
        env = Table(render=False)
        env.model.vis.quality.offsamples = 1
        _ENGINE = env, mj.Renderer(env.model, 240, 320)
    env, renderer = _ENGINE
    spec = scenario(task, group, branch)
    d = record(env, task, group, branch)
    scores = metrics(task, d)
    ok = scores["rmse_mm"] < 3
    if task == "push":
        ok &= (scores["goal_mm"] < 5 and scores["contact_steps"] > 0 and
               scores["lateral_mm"] < 5 and d["qpos"][:,10].max() < .025)
    images = render(env, renderer, d)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **d, **images, frames=ANCHORS)
    path.with_suffix(".tmp").replace(path)
    row = dict(id=name, task=task, group=group, branch=branch, split=split(group),
               prompt=spec["prompt"], sha256=digest(path), metrics=scores, accepted=bool(ok),
               physics={k:spec[k] for k in ("mass","friction","gap")} if task=="push" else {})
    write(receipt, row)
    return row


def main(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    if mj.__version__ != "2.3.7" or digest(REFERENCE) != NORM:
        raise ValueError("Expected replay environment and M1 normalization")
    cfg = dict(version="9a-1", robot="Alicia-M v1.2", assets=REV, mujoco=mj.__version__,
               hz=20, warmup=WARM, anchors=list(ANCHORS), norm_sha256=NORM,
               source={f:digest(Path(__file__).with_name(f+".py")) for f in
                       ("build9a","tasks9","environment","data","motion_data")})
    path = root/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Use a new root for a changed protocol")
    write(path, cfg)
    jobs = [(root,t,g,b) for g in range(50) for t in TASKS for b in range(4)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(generate, jobs):
            rows.append(row)
            if not row["accepted"]:
                print("rejected",row["id"],row["metrics"],flush=True)
            if len(rows)%24==0:
                print(len(rows), "of", len(jobs), flush=True)
    write(root/"manifest.json", dict(protocol=digest(path), episodes=rows))
    print("accepted",sum(r["accepted"] for r in rows),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    main(**vars(parser.parse_args()))
