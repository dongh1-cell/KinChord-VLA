"""Summarize matched scenes, treating repeated training seeds as paired replicates."""
import argparse
import math
from pathlib import Path

import numpy as np

from .motion_data import SEEDS, digest, write
from .motion_protocol import SCENES, ARMS, V1_HASH, read, speed
from .pilot_report import describe, paired

PAIRS=(("L1","L0"),("S1","S0"),("L1","S1"),("L0","S0"),
       ("L1","V1"),("L1","L1-zero"))
GROUPS=("static","moving","unseen","all")


def rate(records):
    result=describe(records)
    moving=[x for x in records if x["task"]!="static"]
    result["opposite"]=sum(x["opposite"] for x in moving)
    result["moving_n"]=len(moving)
    result["no_close"]=sum(x["close"] is None for x in records)
    result["by_speed"]={}
    for v in sorted({x["speed"] for x in moving}):
        xs=[x for x in moving if x["speed"]==v]
        result["by_speed"][str(v)]=dict(n=len(xs),success=sum(x["success"] for x in xs),
                                        opposite=sum(x["opposite"] for x in xs))
    return result


def paired_interval(delta, strata):
    # Every sampled scene carries all its matched arms and seeds together.
    x=np.asarray(delta,float)
    assert x.ndim==2 and x.shape[1]==len(strata)
    means=x.mean(axis=0)
    groups=np.asarray(strata)
    rng=np.random.default_rng(8500)
    sim=np.zeros(5000)
    for v in sorted(set(strata)):
        values=means[groups==v]
        sim+=rng.choice(values,(5000,len(values))).sum(axis=1)
    return dict(scenes=len(means),seeds=len(x),per_seed=x.mean(axis=1).tolist(),
                mean=float(means.mean()),scene_ci95=np.quantile(sim/len(means),[.025,.975]).tolist())


def summarize(run, *, arms=None, comparisons=PAIRS):
    arms=arms or ["V1"]+[f"{a}_{seed}" for seed in SEEDS for a in (*ARMS,"L1-zero")]
    data={}
    for name in arms:
        path=run/"eval"/name/"results.json"
        if not path.exists():
            continue
        rows=read(path)
        assert len(rows)==len(SCENES) and {x["scene"] for x in rows}==set(SCENES)
        sha=V1_HASH if name=="V1" else read(run/name.replace("-zero","").replace("-off","")/"trained.json")["sha256"]
        for x in rows:
            i=x["scene"]
            assert x["weights"]==sha and x["arm"]==name and x["task"]==SCENES[i] and x["speed"]==speed(i)
        data[name]={x["scene"]:x for x in rows}
    result=dict(complete=len(data)==len(arms),groups={},protocol=digest(run/"protocol.json"),
                rollouts=len(data)*len(SCENES))
    for group in GROUPS:
        ids=[i for i,t in SCENES.items() if group=="all" or t==group]
        g={name:{i:rows[i] for i in ids} for name,rows in data.items()}
        out=dict(arms={name:rate(list(rows.values())) for name,rows in g.items()},comparisons={})
        for trial,base in comparisons:
            pairs={}
            scores=[]
            signs=[]
            for seed in SEEDS:
                a=f"{trial}_{seed}"
                b="V1" if base=="V1" else f"{base}_{seed}"
                if a not in g or b not in g:
                    continue
                row=paired(g[b],g[a])
                n=row["additional_success"]+row["lost_success"]
                k=min(row["additional_success"],row["lost_success"])
                row["mcnemar_exact"]=min(1.,2*sum(math.comb(n,j) for j in range(k+1))/2**n)
                pairs[seed]=row
                for metric,arr in [("success",scores),("opposite",signs)]:
                    arr.append([int(g[a][i][metric])-int(g[b][i][metric]) for i in ids
                                if g[a][i][metric] is not None])
            if not pairs:
                continue
            entry=dict(paired=pairs,success_delta=paired_interval(scores,[speed(i) for i in ids]))
            if signs[0]:
                entry["opposite_delta"]=paired_interval(signs,[speed(i) for i in ids if speed(i)])
            out["comparisons"][trial+"_minus_"+base]=entry
        result["groups"][group]=out
    write(run/"summary.json",result)
    print("summary",len(data),len(arms),{k:v["success"] for k,v in result["groups"]["all"]["arms"].items()},flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    summarize(p.parse_args().run)
