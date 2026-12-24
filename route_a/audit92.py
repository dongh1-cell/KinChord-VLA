"""Independent archive, label and matched replay checks for the feedback92 corpus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .build92 import ROOT, ANCHORS, REFERENCE, TASKS, WARM, N, split, protocol, pair_checks
from .data import window
from .feedback92 import Simulator, scenario
from .motion_data import digest, write
from .score9 import air_score, contact_score


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==expected, path)
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def verify(root, row, bins):
    key = row["id"]
    task,g,b = row["task"],row["group"],row["branch"]
    s,n = scenario(task,g,b)
    require(row["split"]==split(g) and row["accepted"] and row["prompt"]==s["prompt"]
            and row["load_n"]==n and key==f"{task}_{g:02}_{b}",key)
    data = read(root/"episodes"/(key+".npz"),row["sha256"])
    load = read(root/"loads"/(key+".npz"),row["load_sha256"])
    require(str(load.pop("parent"))==row["sha256"],key)
    data.update(load)
    require(all(np.isfinite(x).all() for x in data.values()),key)
    require(tuple(data["frames"])==ANCHORS and np.array_equal(data["reference"],s["path"]),key)
    for view in ("overview","wrist_d405"):
        a = data[view]
        require(a.shape==(7,240,320,3) and a.dtype==np.uint8 and np.all(a.std((1,2,3))>2),key)
    require(data["state"].shape==(91,7) and data["sent"].shape==(90,7) and
            data["dynamics"].shape==(90,6,6,2) and data["edges"].shape==(90,6,6,4),key)
    np.testing.assert_allclose(data["torque500"].reshape(-1,25,6).astype(float).mean(1),
                               data["interval_nm"],rtol=1e-5,atol=1e-6)
    require(np.linalg.eigvalsh(data["dynamics"][...,0]).min()>0,key)
    for t in ANCHORS:
        i = t+WARM
        _,a,y,mask = window(data,i)
        k = min(20,N-t)
        require(np.array_equal(mask,np.arange(20)<k),key)
        np.testing.assert_allclose(a[:k,:6]+data["state"][i,:6],data["sent"][i:i+k,:6],atol=4e-7,rtol=0)
        np.testing.assert_allclose(y[:k],np.diff(data["state"][i:i+k+1,:6],axis=0)*20,rtol=1e-6,atol=1e-6)
    scores = air_score(task,b%4,data) if task in TASKS[:3] else contact_score(s,data)
    require(scores["success"] and all(np.isclose(v,row["metrics"][k]) for k,v in scores.items()),key)
    data["bins"] = np.digitize((data["state"][WARM]-bins[0])*2/bins[1]-1,np.linspace(-1,1,257)[:-1])
    return data


def arm_error(d):
    return float(np.sqrt(np.mean(np.sum((d["tcp"][WARM:]-d["reference"])**2,axis=1)))*1000)


def replay(sim, g, b, data, other, material):
    results = {}
    for mode,commands in [("matched",data["sent"]),("swapped",other["sent"]),
                          ("nominal",None),("hold",None),("material_swap",material)]:
        if mode=="material_swap" and material is None:
            continue
        if commands is None:
            rec,scores = sim.run(g,b,mode=mode,details=False)
        else:
            rec,scores = sim.run(g,b,mode="replay",replay=commands[WARM:],details=False)
        if mode=="matched":
            for k in ("state","qpos","tcp","force500","interval_nm"):
                np.testing.assert_allclose(rec[k],data[k],atol=1e-6,rtol=1e-6)
        results[mode] = {**scores,"tracking_mm":arm_error(rec)}
    return results


def audit_task(job):
    root,task,rows,do_replay = job
    stats = json.loads(REFERENCE.read_bytes())["stats"]["state"]
    lo,hi = [np.array(stats[k]) for k in ("q01","q99")]
    samples,results,materials = [],[],[]
    sim = Simulator(task) if do_replay else None
    try:
        for g in range(50):
            group = [verify(root,rows[f"{task}_{g:02}_{b}"],(lo,hi-lo+1e-6)) for b in range(8)]
            is_contact_pair = task in ("push","drawer","wipe")
            for b in range(4):
                a,h = group[b],group[b+4]
                r,s = [rows[f"{task}_{g:02}_{k}"] for k in (b,b+4)]
                require(r["pair"]==s["pair"]==r["id"] and r["material"]==s["material"]
                        and r["prompt"]==s["prompt"] and np.array_equal(a["bins"],h["bins"]),r["id"])
                check = pair_checks(a,h)
                def feature(d):
                    # Targets start at WARM. Every input ends before that interval.
                    q = d["state"][WARM,:6]
                    return {"tau":d["interval_nm"][WARM-8:WARM].mean(0),
                            "u_prev_minus_q":d["sent"][WARM-1,:6]-q,
                            "target":(d["sent"][WARM:WARM+12,:6]-q).ravel()}
                left,right = feature(a),feature(h)
                samples.append(dict(task=task,split=split(g),id=r["id"],**check,
                                    **{k:right[k]-left[k] for k in left}))
                if is_contact_pair:
                    x,z = (0,2) if b%2==0 else (1,3)
                    if b>=2:
                        x,z=x+4,z+4
                    first,last = group[x],group[z]
                    u,v = [rows[f"{task}_{g:02}_{k}"] for k in (x,z)]
                    require(u["prompt"]==v["prompt"] and u["load_n"]==v["load_n"] and
                            u["material"]!=v["material"] and np.array_equal(first["reference"],last["reference"]),task)
                    diff = np.linalg.norm((first["sent"]-last["sent"])[WARM:,:6],axis=1)
                    materials.append(dict(task=task,split=split(g),peak=float(diff.max())))
            if do_replay and split(g)=="test":
                for b,d in enumerate(group):
                    material = group[b^2]["sent"] if is_contact_pair else None
                    modes = replay(sim,g,b,d,group[b^4],material)
                    results.append(dict(task=task,group=g,branch=b,modes=modes))
            if g in (39,44,49):
                print(task,split(g),"verified",flush=True)
    finally:
        if sim:
            sim.close()
    return samples,results,materials


def probe(samples):
    # Zero-intercept least squares on within-pair contrasts. This is equivalent
    # to applying the same linear map to each observation then differencing.
    # It diagnoses recoverability of the action gap, not full task accuracy.
    def matrix(key,part):
        return np.asarray([x[key] for x in samples if x["split"]==part],float)
    target = matrix("target","test")
    rms = lambda x:float(np.sqrt(np.mean(x*x))*1000)
    scores = {"identical_current_observation":rms(target)}
    for key in ("tau","u_prev_minus_q"):
        w = np.linalg.lstsq(matrix(key,"train"),matrix("target","train"),rcond=1e-5)[0]
        scores[key] = rms(target-matrix(key,"test")@w)
    return scores


def summarize(results,task=None):
    rows = [r for r in results if task is None or r["task"]==task]
    if not rows:
        return {}
    stats = {}
    for mode in ("matched","swapped","nominal","hold","material_swap"):
        scores = [r["modes"][mode] for r in rows if mode in r["modes"]]
        if scores:
            means = {k:float(np.mean([s[k] for s in scores])) for k in
                     ("tracking_mm","peak_n","mean_n","endpoint_mm","goal_mm","arrival_mm","radial_mm")
                     if all(k in s for s in scores)}
            stats[mode] = dict(n=len(scores),success=sum(int(s["success"]) for s in scores),**means)
    return stats


def audit(root,out,workers=4,do_replay=True):
    cfg = json.loads((root/"protocol.json").read_bytes())
    meta = json.loads((root/"manifest.json").read_bytes())
    index = root/"loads"/"index.json"
    require(protocol()==cfg and meta["protocol"]==digest(root/"protocol.json") and
            meta["load_index"]==digest(index),"Wrong source or dataset")
    rows = {r["id"]:r for r in meta["episodes"]}
    require(len(rows)==len(meta["episodes"])==2400 and
            json.loads(index.read_bytes())["files"]=={k+".npz":r["load_sha256"] for k,r in rows.items()},"Coverage")
    out.mkdir(parents=True,exist_ok=True)
    samples,results,materials = [],[],[]
    jobs = [(root,t,{k:v for k,v in rows.items() if v["task"]==t},do_replay) for t in TASKS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a,r,m in pool.map(audit_task,jobs):
            samples.extend(a)
            results.extend(r)
            materials.extend(m)
    material_stats = {}
    for task in ("push","drawer","wipe"):
        peaks = np.asarray([r["peak"] for r in materials if r["split"]=="train" and r["task"]==task])
        material_stats[task] = dict(pairs=len(peaks),changed_over_1e_6_rad=int((peaks>1e-6).sum()),
                                     median_peak_mrad_l2=float(1000*np.median(peaks)))
    counts = {sp:sum(r["split"]==sp for r in rows.values()) for sp in ("train","val","test")}
    report = dict(manifest=digest(root/"manifest.json"),script=digest(Path(__file__)),episodes=counts,
                  windows={k:v*len(ANCHORS) for k,v in counts.items()},paired=len(samples),
                  max_initial_state_gap=max(r["initial_state_max"] for r in samples),
                  min_pre_action_tau_gap_nm=min(r["pre_action_nm_l2"] for r in samples),
                  first_cmd_l2_mrad_p0_p50_p100=(1000*np.percentile([r["first_command_rad_l2"] for r in samples],[0,50,100])).tolist(),
                  train_material_pairs=material_stats,heldout_contrast_rmse_mrad=probe(samples),
                  test=summarize(results),by_task={t:summarize(results,t) for t in TASKS},
                  replay_count=sum(len(r["modes"]) for r in results))
    if do_replay:
        require(len(results)==240 and report["test"]["matched"]["success"]==240,"Replay coverage")
        write(out/"replays.json",results)
    write(out/("audit.json" if do_replay else "archive_only.json"),report)
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,default=Path("outputs/feedback92"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--archive-only",dest="do_replay",action="store_false")
    audit(**vars(p.parse_args()))
