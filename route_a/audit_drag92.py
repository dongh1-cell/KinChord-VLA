"""Check every dynamic sample and isolate off-diagonal feedback on held-out scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .audit92 import read, require
from .build92 import ANCHORS, digest, split, write
from .build_drag92 import ROOT, check_triple, drag_protocol
from .data import window
from .drag92 import DragSimulator, PRE, TASKS, score, settings


def verify(root,row):
    task,g,b = row["task"],row["group"],row["branch"]
    key = f"{task}_{g:02}_{b}"
    s,drag,sign = settings(task,g,b)
    require(row["id"]==key and row["accepted"] and row["split"]==split(g) and
            row["sign"]==sign and row["damping"]==drag and row["prompt"]==s["prompt"],key)
    d = read(root/"episodes"/(key+".npz"),row["sha256"])
    l = read(root/"loads"/(key+".npz"),row["load_sha256"])
    require(str(l.pop("parent"))==row["sha256"],key)
    d.update(l)
    require(all(np.isfinite(v).all() for v in d.values()),key)
    require(d["state"].shape==(114,7) and d["sent"].shape==(113,7) and
            d["dynamics"].shape==(113,6,6,2) and d["edges"].shape==(113,6,6,4),key)
    require(np.array_equal(d["reference"],s["path"]) and tuple(d["frames"])==ANCHORS,key)
    require(np.linalg.eigvalsh(d["dynamics"][...,0]).min()>0,key)
    for k in ("overview","wrist_d405"):
        x = d[k]
        require(x.dtype==np.uint8 and x.shape==(7,240,320,3) and np.all(x.std((1,2,3))>2),key)
    np.testing.assert_allclose(d["torque500"].reshape(-1,25,6).astype(float).mean(1),
                               d["interval_nm"],rtol=1e-5,atol=1e-6)
    for t in ANCHORS:
        i = PRE+t
        _,a,y,mask = window(d,i)
        n = min(20,80-t)
        require(np.array_equal(mask,np.arange(20)<n),key)
        np.testing.assert_allclose(a[:n,:6]+d["state"][i,:6],d["sent"][i:i+n,:6],atol=4e-7,rtol=0)
        np.testing.assert_allclose(y[:n],np.diff(d["state"][i:i+n+1,:6],axis=0)*20,atol=1e-6,rtol=1e-6)
    metrics = score(task,b,d)
    require(metrics["success"] and all(np.isclose(v,row["metrics"][k]) for k,v in metrics.items()),key)
    return d


def check(job):
    root,task,first,last,rows = job
    triples,rollouts = [],[]
    sim = DragSimulator(task) if last==50 else None
    try:
        for g in range(first,last):
            for b in range(4):
                items = [rows[f"{task}_{g:02}_{b+k}"] for k in (0,4,8)]
                require(len(set(x["prompt"] for x in items))==1 and items[1]["damping"]==items[2]["damping"],(task,g,b))
                data = [verify(root,r) for r in items]
                gap = check_triple(data)
                def feature(d):
                    q = d["state"][:PRE+1,:6]
                    return dict(velocity=(20*np.diff(q,axis=0)[1:]).ravel(),
                                torque=d["interval_nm"][1:PRE].ravel(),
                                target=(d["sent"][PRE:PRE+12,:6]-q[-1]).ravel())
                a,h = [feature(x) for x in data[1:]]
                raw_gap = max(abs(x["qpos"][PRE,:6]-y["qpos"][PRE,:6]).max() for x in data for y in data)
                triples.append(dict(split=split(g),first_gap=gap,raw_gap=raw_gap,
                                    **{k:h[k]-a[k] for k in a}))
                if sim is None:
                    continue
                for i,d in enumerate(data):
                    branch = b+4*i
                    trials = {}
                    modes = ("matched","nominal","diagonal","swap") if i else ("matched","nominal","diagonal")
                    for mode in modes:
                        if mode in ("matched","swap"):
                            src = d if mode=="matched" else data[3-i]
                            rec,metrics = sim.run(g,branch,mode="replay",replay=src["sent"][PRE:],details=False)
                        else:
                            rec,metrics = sim.run(g,branch,mode=mode,details=False)
                        if mode=="matched":
                            for k in ("qpos","state","tcp","interval_nm"):
                                np.testing.assert_allclose(rec[k],d[k],rtol=1e-6,atol=1e-6)
                        trials[mode] = metrics
                    rollouts.append(dict(task=task,group=g,branch=branch,modes=trials))
            print(task,g,"verified",flush=True)
    finally:
        if sim:
            sim.close()
    return triples,rollouts


def summarize(rows):
    stats = {}
    for key in ("matched","diagonal","nominal","swap"):
        vals = [r["modes"][key] for r in rows if key in r["modes"]]
        if vals:
            stats[key] = dict(n=len(vals),success=sum(v["success"] for v in vals),
                              mean_rmse_mm=float(np.mean([v["rmse_mm"] for v in vals])))
    return stats


def probe(triples):
    # Fit a linear response to the signed paired differences. Group-held-out
    # evaluation. Same current state and same previous commands imply zero gap.
    def matrix(key,part):
        return np.array([r[key] for r in triples if r["split"]==part],float)
    y = matrix("target","test")
    rms = lambda x:float(1000*np.sqrt(np.mean(x*x)))
    scores = {"identical_rgb_state_and_commands":rms(y)}
    for name,keys in [("velocity",["velocity"]),("torque",["torque"]),("both",["velocity","torque"])]:
        x,z = (np.hstack([matrix(k,p) for k in keys]) for p in ("train","test"))
        # Fixed ridge penalty, no centering across held-out examples.
        w = np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@matrix("target","train"))
        scores[name] = rms(y-z@w)
    return scores


def audit(root,out,workers):
    idx = root/"loads"/"index.json"
    manifest = json.loads((root/"manifest.json").read_bytes())
    require(drag_protocol()==json.loads((root/"protocol.json").read_bytes()) and
            digest(root/"protocol.json")==manifest["protocol"] and digest(idx)==manifest["load_index"],root)
    rows = {r["id"]:r for r in manifest["episodes"]}
    require(len(rows)==len(manifest["episodes"])==1200 and
            json.loads(idx.read_bytes())["files"]=={k+".npz":r["load_sha256"] for k,r in rows.items()},"Coverage")
    jobs = [(root,t,i,i+5,{k:v for k,v in rows.items() if v["task"]==t and i<=v["group"]<i+5})
            for i in range(0,50,5) for t in TASKS]
    triples,rolls = [],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a,b in pool.map(check,jobs):
            triples.extend(a)
            rolls.extend(b)
    strong = [r for r in rolls if r["branch"]>=4]
    counts = {p:sum(r["split"]==p for r in rows.values()) for p in ("train","val","test")}
    report = dict(manifest=digest(root/"manifest.json"),script=digest(Path(__file__)),episodes=counts,
                  windows={k:v*7 for k,v in counts.items()},triples=len(triples),
                  raw_initial_joint_max_rad=max(t["raw_gap"] for t in triples),
                  first_cmd_opposite_l2_mrad_p0_p50_p100=(1000*np.percentile([t["first_gap"] for t in triples],[0,50,100])).tolist(),
                  heldout_contrast_rmse_mrad=probe(triples),test=summarize(rolls),
                  high=summarize(strong),high_by_task={t:summarize([r for r in strong if r["task"]==t]) for t in TASKS},
                  replay_count=sum(len(r["modes"]) for r in rolls))
    require(len(triples)==400 and report["test"]["matched"]["success"]==120,"Incomplete")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"replays.json",rolls)
    write(out/"audit.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,default=Path("outputs/drag92"))
    p.add_argument("--workers",type=int,default=4)
    audit(**vars(p.parse_args()))
