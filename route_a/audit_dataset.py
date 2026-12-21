"""Validate every materialized window, then exercise the actual model interface."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from .build_dataset import digest, require, save, stats
from .data import feedback_history
from .dataset import Dataset, load_episode
from .environment import AliciaMPickPlaceEnv, TASK_PROMPT
from .moving import MovingTrayEnv


def audit(root):
    m = json.loads((root/"manifest.json").read_text())
    require(m["task_prompt"] == TASK_PROMPT and (m["pre"],m["steps"])==(10,108),"task")
    require(len({e["seed"] for e in m["episodes"]})==len(m["episodes"])==200,"seeds")
    require(len({e["id"] for e in m["episodes"]})==200,"duplicate ids")
    results = dict(manifest_sha256=digest(root/"manifest.json"),norm_sha256=m["norm_sha256"],
                   sources=m["sources"], bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
                   build_seconds=m["build_seconds"],mujoco=m["mujoco"])
    owners,seen = {},set()
    for split in ("train","validation"):
        ds = Dataset(root,split)
        counts = Counter()
        valid = 0
        maxerr = 0.
        states,actions = [],[]
        for i,e in enumerate(ds.episodes):
            folder = root/e["id"]
            for name,sha in e["files"].items():
                require(digest(folder/name)==sha,f"hash {folder/name}")
            require(owners.setdefault(e["group"],split)==split, "source group overlap")
            counts[e["task"]]+=1
            ids = json.loads((folder/"supports.json").read_text())
            require(set(ids)=={"state","action","overview","wrist_d405"},"support streams")
            for stream,keys in ids.items():
                require(len(keys)==dict(state=119,action=118,overview=108,wrist_d405=108)[stream],"support length")
                for key in keys:
                    require(key not in seen,"duplicate support")
                    seen.add(key)
            d = load_episode(folder)
            require(all(d[k].shape==(108,240,320,3) and d[k].dtype==np.uint8
                        for k in ("overview","wrist_d405")),"RGB")
            require(d["edges"].shape==(118,6,6,4) and d["qvel"].shape==(118,6),"physical inputs")
            require(np.allclose(d["qvel"][1:],np.diff(d["state"][:-1,:6],axis=0)/.05),"past velocity")
            require(np.allclose(d["edges"],d["edges"].swapaxes(1,2)),"geometry symmetry")
            require(np.allclose(d["edges"][...,2:],d["edges"][...,:2]*
                                d["qvel"][:,:,None,None]*d["qvel"][:,None,:,None]),"velocity edges")
            high = np.load(folder/"time500_ns.npy")
            require(len(high)==2951 and np.all(np.diff(high)==2_000_000)
                    and np.array_equal(high[::25],np.load(folder/"timestamps_ns.npy")),"clocks")
            if split=="train":
                states.append(d["state"][ds.pre:-1])
            for j in range(ds.length):
                hist,a,y,mask = ds.raw(i*ds.length+j)
                t = j+ds.pre
                n = min(20,ds.length-j)
                require(hist[-1].all() and np.array_equal(mask,np.arange(20)<n),"mask")
                require(np.allclose(hist[1],d["edges"][t-7:t+1]),"history edge alignment")
                require(np.allclose(hist[0][...,3],d["sent"][t-8:t,:6]-d["state"][t-7:t+1,:6]),
                        "command leakage")
                require(np.allclose(a[:n,:6],d["sent"][t:t+n,:6]-d["state"][t,:6],atol=3e-7)
                        and np.allclose(a[:n,6],d["sent"][t:t+n,6]),"action labels")
                truth = np.diff(d["state"][t:t+n+1,:6],axis=0)/.05
                maxerr = max(maxerr,float(abs(truth-y[:n]).max()))
                require(maxerr<1e-5 and not y[n:].any() and not a[n:].any(),"response labels")
                valid+=n
                if split=="train":
                    actions.append(a[mask])
        if split=="train":
            require(stats(states,actions)==ds.stats,"training-only quantiles")
        expected = 90 if split=="train" else 10
        require(counts=={"static":expected,"moving":expected},"task counts")
        results[split]=dict(episodes=dict(counts),anchors=len(ds),valid_targets=valid,
                            padded_targets=len(ds)*20-valid,max_label_error_rad_s=maxerr)
        print(split,results[split],flush=True)
    require(len(seen)==90600, "support count")
    results["unique_supports"]=len(seen)
    results["requests_clipped"]=sum(e["files"]["request.npy"]!=e["files"]["sent.npy"]
                                    for e in m["episodes"])
    results["max_replay_error"]={key:max(e["max_state_error"][key] for e in m["episodes"])
                                  for key in ("joint_rad","gripper_units")}
    return results


def compare_online(root):
    compared = 0
    for task, cls in (("static", AliciaMPickPlaceEnv), ("moving", MovingTrayEnv)):
        env = cls(render=False)
        try:
            for split in ("train", "validation"):
                ds = Dataset(root, split, task)
                for i, e in enumerate(ds.episodes):
                    d = load_episode(root/e["id"])
                    for j in (0, 32, 107):
                        t = ds.pre+j
                        online = feedback_history(env, d["state"][:t+1], d["sent"][:t])
                        offline = ds.raw(i*ds.length+j)[0]
                        for a, b in zip(online, offline, strict=True):
                            np.testing.assert_array_equal(a, b)
                        compared += 1
        finally:
            env.close()
    return compared


def smoke(root):
    import jax
    from dataclasses import replace
    from .model import config, RouteA
    key = jax.random.key(42)
    cfg = replace(config(small=True),max_token_len=200)
    net = RouteA(cfg.create(key),cfg,"D",key)
    result = {}
    for split in ("train","validation"):
        ds = Dataset(root,split)
        picks=[0,107,len(ds)//2+32,len(ds)-1]
        batch = ds.batch(picks)
        obs,a,h,y,mask = batch
        for i,idx in enumerate(picks):
            e,t = ds.locate(idx)
            data = load_episode(ds.root/e["id"])
            k=t+ds.pre
            decoded=ds.adapter.decode(a[i],data["state"][k])
            n=int(mask[i].sum())
            np.testing.assert_allclose(decoded[:n],data["sent"][k:k+n],atol=1e-4,rtol=1e-6)
        loss,pred=net.loss(key,*batch,train=False)
        require(np.isfinite(float(loss)) and pred.shape==(4,20,6) and np.isfinite(pred).all(),"forward")
        result[split]=dict(indices=picks,loss=float(loss),actions=list(a.shape),
                           velocity=list(y.shape),history=[list(x.shape) for x in h],
                           valid=np.asarray(mask.sum(-1)).tolist(),tokens=np.asarray(obs.tokenized_prompt_mask.sum(-1)).tolist())
        print(split,result[split],flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    receipt=audit(args.dataset)
    receipt["online_matches"]=compare_online(args.dataset)
    receipt["cpu_smoke"]=smoke(args.dataset)
    receipt["passed"]=True
    save(args.out,receipt)
