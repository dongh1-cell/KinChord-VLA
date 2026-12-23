"""Audit all recorded decisions and smoke-test the M1 adapter on each partition."""
import json

import numpy as np

from .build9a import ANCHORS, ROOT, REFERENCE, NORM
from .data import window
from .dataset9a import Pilot9, catalog, schedule
from .inputs import prompt_ids
from .motion_data import digest, visual_delta, write
from .tasks9 import TASKS, WARM, N, scenario, metrics


def audit(root=ROOT):
    rows = catalog(root)
    results = dict(manifest=digest(root/"manifest.json"), tasks={}, splits={})
    assert digest(REFERENCE)==NORM
    splits = ("train","val","test")
    for name in splits:
        plan = schedule(rows, name, 42)
        assert len(set(plan)) == len(plan)
        results["splits"][name] = dict(episodes=len(plan)//len(ANCHORS), windows=len(plan))
    seen = set()
    adapter = Pilot9(root=root).adapter("check")
    tokens = []
    for task in TASKS:
        errors, visible, by_sign = [], [], {-1:[], 1:[]}
        arrivals = {15:[],20:[]}
        for key,row in rows.items():
            if row["task"] != task:
                continue
            path = root/(key+".npz")
            assert digest(path)==row["sha256"] and row["accepted"]
            with np.load(path, allow_pickle=False) as f:
                d = dict(f)
            assert all(np.isfinite(a).all() for a in d.values())
            spec = scenario(task,row["group"],row["branch"])
            assert row["prompt"] == spec["prompt"]
            np.testing.assert_allclose(d["reference"],spec["path"])
            assert d["sent"].shape==(WARM+N,7) and d["state"].shape==(WARM+N+1,7)
            np.testing.assert_allclose(np.diff(d["time"]),.05)
            np.testing.assert_allclose(d["state"][:,:6],d["qpos"][:,:6])
            np.testing.assert_allclose(d["qvel"][1:],np.diff(d["state"][:-1,:6],axis=0)/.05)
            assert d["edges"].shape==(WARM+N,6,6,4)
            assert tuple(d["frames"])==ANCHORS
            signature = d["state"].tobytes()
            assert signature not in seen
            seen.add(signature)
            for view in ("overview","previous","wrist_d405"):
                im = d[view]
                assert im.shape==(len(ANCHORS),240,320,3) and im.dtype==np.uint8
                assert (np.ptp(im,axis=(1,2,3))>30).all()
            np.testing.assert_array_equal(d["previous"][0],d["overview"][0])
            for i,t in enumerate(ANCHORS):
                k = WARM+t
                h,a,y,valid = window(d,k)
                assert h[-1].all() and valid.sum()==min(20,N-t)
                pred = a[valid].astype(float)
                pred[:,:6] += d["state"][k,:6]
                np.testing.assert_allclose(pred,d["sent"][k:k+len(pred)],atol=1e-5)
                np.testing.assert_allclose(y[valid],np.diff(d["state"][k:k+len(pred)+1,:6],axis=0)/.05,atol=1e-6)
                _,mask = prompt_ids(adapter.processor,adapter.normalize(d["state"][k],"state"),row["prompt"])
                tokens.append(int(mask.sum()))
                assert not mask[-7:].any()
                if t:
                    delta = visual_delta(d["previous"][i],d["overview"][i],True)
                    visible.append(int(delta[3]))
                    by_sign[spec["sign"]].append(int(delta[3]))
            result = metrics(task,d)
            assert result==row["metrics"]
            if task=="brake":
                step = 15 if row["branch"]>=2 else 20
                err = np.linalg.norm(d["tcp"][WARM:]-d["reference"],axis=1)*1000
                arrivals[step].append(float(err[[step,step+40]].mean()))
            errors.append(result)
        def summary(key):
            x = [r[key] for r in errors]
            return dict(median=float(np.median(x)),max=float(max(x)),min=float(min(x)))
        results["tasks"][task] = dict(count=len(errors),rmse_mm=summary("rmse_mm"),
            detected=sum(visible), eligible=len(visible), by_sign={k:float(np.mean(v)) for k,v in by_sign.items()})
        if task=="push":
            for k in ("goal_mm","contact_steps","lateral_mm"):
                results["tasks"][task][k] = summary(k)
        if task=="brake":
            results["tasks"][task]["fixed_20_60_mm"] = summary("stop_mm")
            results["tasks"][task]["arrival_median_mm"] = {k:float(np.median(v)) for k,v in arrivals.items()}
    results["max_tokens"] = max(tokens)
    results["unique_trajectories"] = len(seen)
    results["smoke_windows"] = 0
    for name in splits:
        ds = Pilot9(name,root)
        for task in TASKS:
            key = next(k for k,row in rows.items() if row["task"]==task and row["split"]==name)
            for t in (0,36,72):
                obs,a,h,y,mask,x = ds.example(key,t)
                d = ds.episode(key)
                u = ds.adapter(rows[key]["prompt"]).decode(a[0],d["state"][WARM+t])
                n = int(mask.sum())
                np.testing.assert_allclose(u[:n],d["sent"][WARM+t:WARM+t+n],atol=.0001,rtol=1e-6)
                assert y.shape==(1,20,6) and x.shape==(1,4) and obs.state.shape==(1,32)
                results["smoke_windows"] += 1
    if (root/"side"/"index.json").exists():
        side = {s:dict(eligible=0,visible=0,moving=0,correct=0) for s in (-1,1)}
        for name in splits:
            ds = Pilot9(name,root,side_push=True)
            for key,row in rows.items():
                if row["task"]!="push" or row["split"]!=name:
                    continue
                data = ds.episode(key)
                sign = scenario("push",row["group"],row["branch"])["sign"]
                for i,t in enumerate(ANCHORS[1:],start=1):
                    x = visual_delta(data["previous"][i],data["overview"][i],True)
                    side[sign]["eligible"] += 1
                    side[sign]["visible"] += int(x[3])
                    if t in (36,48,60):
                        side[sign]["moving"] += 1
                        side[sign]["correct"] += int(x[0]*sign>0)
        results["side_push"] = side
    write(root/"audit.json",results)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    audit()
