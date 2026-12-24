"""Generate dynamic response triples without modifying the static-load dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .build92 import protocol, split, save, digest, write
from .drag92 import TASKS, PRE, RESOLUTION, settings, DragSimulator

ROOT = Path("datasets/alicia_m_drag92")


def drag_protocol():
    p = protocol()
    p.update(version="drag92-v1",load_model="viscous coupling of joints 1 and 3",
             branches=12,task_order=list(TASKS),warmup=PRE,resolution_rad=RESOLUTION)
    for name in ("drag92","build_drag92"):
        p["source"][name] = digest(Path(__file__).with_name(name+".py"))
    return p


def check_triple(group):
    ref = group[0]
    for r in group[1:]:
        for k in ("overview","wrist_d405"):
            if not np.array_equal(ref[k][0],r[k][0]):
                raise ValueError("Different initial RGB: "+k)
        if not (np.array_equal(r["state"][PRE],ref["state"][PRE]) and
                np.array_equal(r["sent"][:PRE],ref["sent"][:PRE]) and
                np.array_equal(r["reference"],ref["reference"])):
            raise ValueError("Unmatched initial observation or probing controls")
    lo,neg,pos = group
    gap = np.linalg.norm(neg["sent"][PRE,:6]-pos["sent"][PRE,:6])
    if gap < .005:
        raise ValueError("Insufficient first-action separation")
    return float(gap)


def generate(job):
    root,task,first,last = job
    engine = DragSimulator(task,True)
    rows = []
    try:
        for g in range(first,last):
            for b in range(4):
                key = f"{task}_{g:02}_{b}"
                path = root/"triples"/(key+".json")
                if path.exists():
                    triplet = json.loads(path.read_bytes())["episodes"]
                    for r in triplet:
                        for sub,h in [("episodes","sha256"),("loads","load_sha256")]:
                            if digest(root/sub/(r["id"]+".npz"))!=r[h]:
                                raise ValueError("Corrupt file "+r["id"])
                    rows.extend(triplet)
                    continue
                data,triplet = [],[]
                for k in (b,b+4,b+8):
                    s,drag,sign = settings(task,g,k)
                    rec,scores = engine.run(g,k)
                    name = f"{task}_{g:02}_{k}"
                    if not scores["success"] or not all(np.isfinite(x).all() for x in rec.values()):
                        raise ValueError((name,scores))
                    triplet.append(dict(id=name,task=task,group=g,branch=k,pair=key,split=split(g),
                                        accepted=True,prompt=s["prompt"],damping=drag,sign=sign,metrics=scores))
                    data.append(rec)
                try:
                    gap = check_triple(data)
                except ValueError as exc:
                    raise ValueError(key) from exc
                for r,d in zip(triplet,data,strict=True):
                    file = r["id"]+".npz"
                    loads = {k:d.pop(k).astype("f") for k in ("interval_nm","dynamics")}
                    r["sha256"] = save(root/"episodes"/file,d)
                    loads["parent"] = np.array(r["sha256"])
                    r["load_sha256"] = save(root/"loads"/file,loads)
                write(path,dict(episodes=triplet,gap_rad=gap))
                rows.extend(triplet)
            if (g+1)%5==0:
                print(task,g+1,"of",last,flush=True)
    finally:
        engine.close()
    return rows


def build(root,workers):
    cfg = drag_protocol()
    root.mkdir(parents=True,exist_ok=True)
    lock = root/"protocol.json"
    if lock.exists():
        if json.loads(lock.read_bytes())!=cfg:
            raise ValueError("Use a fresh directory")
    elif not any(root.iterdir()):
        write(lock,cfg)
    else:
        raise ValueError("Expected new or matching directory")
    for d in ("episodes","loads","triples"):
        (root/d).mkdir(exist_ok=True)
    jobs = [(root,task,i,i+5) for i in range(0,50,5) for task in TASKS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = sorted((r for part in pool.map(generate,jobs) for r in part),key=lambda r:r["id"])
    if len(rows)!=1200 or len({r["id"] for r in rows})!=1200:
        raise ValueError("Incomplete triples")
    index = root/"loads"/"index.json"
    write(index,dict(version="actuator_mean_500hz_v1",files={r["id"]+".npz":r["load_sha256"] for r in rows}))
    write(root/"manifest.json",dict(protocol=digest(lock),load_index=digest(index),episodes=rows))
    print("DONE",len(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=6)
    build(**vars(p.parse_args()))
