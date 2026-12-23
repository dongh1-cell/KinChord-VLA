"""Verify contact dynamics, feedback labels, prompt budget, split and M1 decoding."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .build9b import ROOT, TASKS, ANCHORS, digest, write
from .contact9 import WARM, scenario
from .data import window
from .inputs import prompt_ids
from .motion_data import visual_delta
from .score9 import contact_score
from .six9 import Six, inputs


def audit():
    seen = set()
    summary = dict(inputs={str(p):digest(p) for p in inputs()},tasks={},splits={},smoke=0)
    metrics = {task:[] for task in TASKS}
    visible = {task:[] for task in TASKS}
    n_tokens = 0
    side_visible = 0
    groups = set()
    proto = json.loads((ROOT/"protocol.json").read_bytes())
    for module,sha in proto["source"].items():
        assert sha==digest(Path(__file__).with_name(module+".py"))
    for part,n in [("train",6720),("val",840),("test",840)]:
        ds = Six(part)
        ids = {k for k,r in ds.rows.items() if r["split"]==part}
        current = {ds.rows[key]["group"] for key in ids}
        assert current.isdisjoint(groups)
        groups.update(current)
        for seed in (8501,8502,8503):
            plan = ds.epoch(seed)
            assert len(plan)==len(set(plan))==n
            assert {k for k,t in plan}==ids
            for i in range(0,n,6):
                assert len({ds.rows[k]["task"] for k,t in plan[i:i+6]})==6
        summary["splits"][part] = dict(episodes=len(ids),windows=n,groups=len(current))
        for key in sorted(ids):
            r = ds.rows[key]
            task = r["task"]
            if task not in TASKS:
                continue
            spec = scenario(task,r["group"],r["branch"])
            path = ROOT/(key+".npz")
            assert digest(path)==r["sha256"] and r["prompt"]==spec["prompt"] and r["physics"]==spec["physics"]
            with np.load(path,allow_pickle=False) as f:
                d = dict(f)
            assert all(np.isfinite(v).all() for v in d.values())
            h = sha256(d["state"].tobytes()).hexdigest()
            assert h not in seen,key
            seen.add(h)
            assert d["force500"].shape==(2250,3) and d["velocity500"].shape==(2250,6)
            assert d["state"].shape==(91,7) and d["sent"].shape==(90,7)
            assert d["edges"].shape==(90,6,6,4) and tuple(d["frames"])==ANCHORS
            np.testing.assert_allclose(d["reference"],spec["path"])
            np.testing.assert_allclose(d["state"][:,:6],d["qpos"][:,:6])
            np.testing.assert_allclose(np.diff(d["time"]),.05)
            np.testing.assert_allclose(d["qvel"][1:],np.diff(d["state"][:-1,:6],axis=0)/.05)
            np.testing.assert_allclose(d["velocity500"].reshape(90,25,6).sum(1)*.002,
                                       np.diff(d["state"][:,:6],axis=0),atol=1e-9)
            score = contact_score(spec,d)
            assert score==r["metrics"] and score["success"],key
            metrics[task].append(score)
            for view in ("overview","wrist_d405","previous"):
                v = d[view]
                assert v.shape==(7,240,320,3) and v.dtype==np.uint8 and (np.ptp(v,axis=(1,2,3))>30).all()
            adapter = ds.contact.adapter(r["prompt"])
            if task=="insert":
                side = ds.contact.episode(key)
                side_visible += sum(int(visual_delta(p,c,True)[3]) for p,c in
                                    zip(side["previous"][1:],side["overview"][1:]))
            for i,t in enumerate(ANCHORS):
                k = WARM+t
                history,a,y,mask = window(d,k)
                assert history[-1].all() and mask.sum()==min(20,80-t)
                u = adapter.decode(adapter.normalize(a,"actions"),d["state"][k])
                np.testing.assert_allclose(u[mask],d["sent"][k:k+mask.sum()],atol=1e-4)
                np.testing.assert_allclose(y[mask],np.diff(d["state"][k:k+mask.sum()+1,:6],axis=0)/.05,atol=1e-6)
                _,valid = prompt_ids(adapter.processor,adapter.normalize(d["state"][k],"state"),r["prompt"])
                n_tokens = max(n_tokens,int(valid.sum()))
                assert not valid[-7:].any()
                if t:
                    visible[task].append(int(visual_delta(d["previous"][i],d["overview"][i],True)[3]))
            if r["group"]==min(current):
                for t in (0,36,72):
                    obs,a,h,v,mask,x = ds.example(key,t)
                    assert a.shape==(1,20,32) and v.shape==(1,20,6) and x.shape==(1,4)
                    assert mask.sum()==min(20,80-t)
                    summary["smoke"] += 1
        print(part,n,flush=True)
    for task,rows in metrics.items():
        summary["tasks"][task] = dict(n=len(rows),visible=sum(visible[task]),pairs=len(visible[task]),
            quantiles={k:np.percentile([r[k] for r in rows],[0,50,100]).tolist()
                       for k,v in rows[0].items() if not isinstance(v,bool)})
    assert len(seen)==600
    summary.update(unique=len(seen),max_tokens=n_tokens,insert_side_visible=side_visible)
    write(ROOT/"audit.json",summary)
    print(summary["tasks"])


if __name__=="__main__":
    audit()
