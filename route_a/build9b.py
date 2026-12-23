"""Build contact pilot without touching the Phase 9A root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .assets import REV
from .build9a import ANCHORS, NORM, REFERENCE, render, split
from .contact9 import TASKS, Contact, record, scenario
from .motion_data import digest, write
from .score9 import contact_score

ROOT = Path("datasets/alicia_m_9b")
ENGINES = {}


def generate(args):
    root, task, group, branch = args
    name = f"{task}_{group:02}_{branch}"
    path = root/(name+".npz")
    receipt = root/(name+".json")
    if receipt.exists():
        row = json.loads(receipt.read_bytes())
        if row["sha256"]!=digest(path):
            raise ValueError(name)
        return row
    if task not in ENGINES:
        env = Contact(task)
        ENGINES[task] = env,mj.Renderer(env.model,240,320)
    env,renderer = ENGINES[task]
    spec = scenario(task,group,branch)
    data = record(env,spec)
    scores = contact_score(spec,data)
    images = render(env,renderer,data)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**data,**images,frames=ANCHORS)
    path.with_suffix(".tmp").replace(path)
    row = dict(id=name,task=task,group=group,branch=branch,split=split(group),
               prompt=spec["prompt"],physics=spec["physics"],metrics=scores,
               accepted=scores["success"],sha256=digest(path))
    write(receipt,row)
    return row


def main(root,workers):
    if mj.__version__!="2.3.7" or digest(REFERENCE)!=NORM:
        raise ValueError("Expected MuJoCo 2.3.7 and M1 normalization")
    root.mkdir(exist_ok=True,parents=True)
    cfg = dict(version="9b-1",robot="Alicia-M v1.2",assets=REV,mujoco=mj.__version__,
               hz=20,warmup=10,anchors=list(ANCHORS),norm_sha256=NORM,
               force500=["tool_normal_N","seat_normal_N","other_fixture_normal_N"],
               source={f:digest(Path(__file__).with_name(f+".py")) for f in
                       ("contact9","build9b","score9","build9a","tasks9","data","environment","motion_data")})
    path = root/"protocol.json"
    if path.exists() and json.loads(path.read_bytes())!=cfg:
        raise ValueError("Different protocol, use a fresh root")
    write(path,cfg)
    jobs = [(root,t,g,b) for t in TASKS for g in range(50) for b in range(4)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(generate,jobs):
            rows.append(row)
            if not row["accepted"]:
                print("rejected",row["id"],row["metrics"],flush=True)
            if len(rows)%40==0:
                print(len(rows),flush=True)
    write(root/"manifest.json",dict(protocol=digest(path),episodes=rows))
    print("accepted",sum(x["accepted"] for x in rows))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=3)
    main(**vars(p.parse_args()))
