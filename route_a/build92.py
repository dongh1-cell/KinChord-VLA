"""Build paired Alicia-M closed-loop demonstrations locally, never in a Phase 9 root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from . import assets
from .build9a import ANCHORS, NORM, REFERENCE, split
from .feedback92 import Simulator, TASKS, WARM, N, scenario
from .motion_data import digest, write

ROOT = Path("datasets/alicia_m_feedback92")
TASK_ORDER = ("insert","wipe","drawer","push","brake","eight")


def protocol():
    if mj.__version__!="2.3.7" or digest(REFERENCE)!=NORM:
        raise ValueError("Use the replay environment and M1 normalization")
    files = json.loads(assets.LOCK.read_bytes())
    for name, h in files.items():
        if digest(assets.ROOT/name) != h:
            raise ValueError("Simulator asset mismatch: "+name)
    return dict(version="feedback92-v1",robot="Alicia-M v1.2",mujoco=mj.__version__,
                assets=assets.REV,asset_lock=digest(assets.LOCK),norm=NORM,load_model="world -Z tool0 force (N)",
                groups=50,branches=8,hz=20,physics_hz=500,anchors=list(ANCHORS),
                train_groups=[0,39],val_groups=[40,44],test_groups=[45,49],
                warmup=WARM,length=N,task_order=list(TASKS),source={
                    n:digest(Path(__file__).with_name(n+".py")) for n in
                    ("feedback92","build92","environment","data","eval9","score9","contact9","tasks9",
                     "build9a","side9a","side9b","motion_data")})


def save(path, arrays):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)
    return digest(path)


def pair_checks(a,b):
    for key in ("overview","wrist_d405"):
        if not np.array_equal(a[key][0],b[key][0]):
            raise ValueError(f"Initial {key} differs")
    if not np.array_equal(a["reference"],b["reference"]):
        raise ValueError("Different reference paths")
    state_gap = np.max(np.abs(a["state"][WARM]-b["state"][WARM]))
    tau_gap = np.linalg.norm((a["interval_nm"]-b["interval_nm"])[WARM-1])
    u_gap = np.linalg.norm((a["sent"]-b["sent"])[WARM,:6])
    if not (state_gap<1e-8 and tau_gap>.1 and u_gap>.001):
        raise ValueError((state_gap,tau_gap,u_gap))
    return dict(initial_state_max=float(state_gap),pre_action_nm_l2=float(tau_gap),
                first_command_rad_l2=float(u_gap))


def generate_pair(engine,root,task,group,b):
    key = f"{task}_{group:02}_{b}"
    receipt = root/"pairs"/(key+".json")
    if receipt.exists():
        pair = json.loads(receipt.read_bytes())
        for r in pair["episodes"]:
            for folder,k in (("episodes","sha256"),("loads","load_sha256")):
                if digest(root/folder/(r["id"]+".npz"))!=r[k]:
                    raise ValueError("Changed data: "+r["id"])
        return pair
    data, rows = [],[]
    for branch in (b,b+4):
        s,n = scenario(task,group,branch)
        record,result = engine.run(group,branch)
        if not all(np.isfinite(v).all() for v in record.values()):
            raise ValueError("Non-finite sample")
        name = f"{task}_{group:02}_{branch}"
        data.append(record)
        rows.append(dict(id=name,pair=key,task=task,group=group,branch=branch,split=split(group),
                         prompt=s["prompt"],load_n=n,accepted=result["success"],metrics=result,
                         material=s.get("physics",{k:s[k] for k in ("mass","friction","gap") if task=="push"})))
    if rows[0]["prompt"]!=rows[1]["prompt"] or rows[0]["material"]!=rows[1]["material"]:
        raise ValueError("Different scene descriptions "+key)
    pair = dict(id=key,episodes=rows,checks=pair_checks(*data))
    for r,record in zip(rows,data,strict=True):
        file = r["id"]+".npz"
        loads = {field:record.pop(field).astype("f") for field in ("interval_nm","dynamics")}
        r["sha256"] = save(root/"episodes"/file,record)
        loads["parent"] = np.array(r["sha256"])
        r["load_sha256"] = save(root/"loads"/file,loads)
        if not r["accepted"]:
            print("FAILED",r["id"],r["metrics"],flush=True)
    write(receipt,pair)
    return pair


def generate(job):
    root,task,begin,end = job
    engine = Simulator(task,render=True)
    pairs = []
    try:
        for g in range(begin,end):
            for b in range(4):
                try:
                    pairs.append(generate_pair(engine,root,task,g,b))
                except Exception as exc:
                    raise RuntimeError((task,g,b)) from exc
            if (g+1)%5==0:
                print(task,g+1,"of",end,round(time.time()),flush=True)
    finally:
        engine.close()
    return pairs


def build(root,workers):
    if not 1<=workers<=12:
        raise ValueError("Use 1..12 workers")
    p = protocol()
    root.mkdir(parents=True,exist_ok=True)
    lock = root/"protocol.json"
    if lock.exists():
        if json.loads(lock.read_bytes())!=p:
            raise ValueError("Protocol changed. Choose a new root.")
    elif any(root.iterdir()):
        raise ValueError("Expected new or matching root")
    else:
        write(lock,p)
    for name in ("pairs","episodes","loads"):
        (root/name).mkdir(exist_ok=True)
    start=time.monotonic()
    chunks = [(0,25),(25,50)] if workers>6 else [(0,50)]
    jobs = [(root,t,i,j) for i,j in chunks for t in TASK_ORDER]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = [p for part in pool.map(generate,jobs) for p in part]
    rows = sorted((r for pair in pairs for r in pair["episodes"]),key=lambda r:r["id"])
    failed = [r["id"] for r in rows if not r["accepted"]]
    if failed or len(rows)!=2400 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError(("Incomplete data",len(rows),failed))
    index = root/"loads"/"index.json"
    write(index,dict(version="actuator_mean_500hz_v1",files={r["id"]+".npz":r["load_sha256"] for r in rows}))
    write(root/"manifest.json",dict(protocol=digest(lock),load_index=digest(index),episodes=rows))
    print("DONE",len(rows),"episodes",round(time.monotonic()-start,2),"seconds",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=6)
    build(**vars(p.parse_args()))
