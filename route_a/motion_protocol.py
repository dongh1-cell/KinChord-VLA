"""KinChord-VLA 8.5 paired design. No privileged simulation signals enter the policy."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .motion_data import BASE, ROOT, LAG, SEEDS, STEPS, check, digest, plan, required, validation, visual_delta
from .moving import scenario

ARMS = ("L1","L0","S1","S0")
SOURCE = Path("outputs/prefix678_s42")
V1_HASH = "2f06b3366fd721eb6af81929345c9f24f0247b40dfa1d43405bb4c77399601be"
V1_DATA = "3d8a8d709ee0172df6a1e637678235a7233ec32f501c5d24804f1017f1ac13b4"
# 120 static, 240 familiar moving speeds (60 each), 80 unseen speeds (40 each).
SCENES = {**dict.fromkeys(range(82600,82720),"static"),
          **dict.fromkeys(range(92600,92840),"moving"),
          **dict.fromkeys(range(93000,93080),"unseen")}


def speed(i):
    if SCENES[i]=="static":
        return 0.
    if SCENES[i]=="unseen":
        return .05 if i%2 else -.05
    return scenario(i)[2]


def read(path):
    return json.loads(path.read_bytes())


def audit():
    m=read(ROOT/"manifest.json")
    assert m["source"]==digest(Path(__file__).with_name("motion_data.py"))
    assert m["steps"]==STEPS and m["lag"]==LAG and m["seeds"]==list(SEEDS)
    specs=required()
    assert len(m["episodes"])==len(specs)==960
    sources=set()
    hits=0
    replaced=[]
    signatures=set()
    for e in m["episodes"]:
        i=e["seed"]
        frames=specs.pop((e["task"],i))
        path=ROOT/f"{i}.npz"
        assert frames==e["frames"] and digest(path)==e["sha256"]
        with np.load(path,allow_pickle=False) as f:
            d=dict(f)
        check(d,frames)
        src=int(d["source_seed"])
        assert src==e["source_seed"] and src not in sources and src not in SCENES
        sources.add(src)
        if src!=i:
            replaced.append([i,src])
        signatures.add(d["sent"].tobytes())
        if e["task"]=="moving" and 12 in frames and 8 in frames:
            assert scenario(i)[2]==scenario(src)[2]
            delta=visual_delta(d["overview"][frames.index(8)],d["overview"][frames.index(12)],True)
            hits+=int(delta[0]*scenario(src)[2]>0)
    assert not specs and len(signatures)==960
    assert hits>=480, f"Check camera convention, correct directions {hits} of 490"
    info={}
    for seed in SEEDS:
        small,large=plan(seed,False),plan(seed,True)
        assert [(a,t) for a,_,t in small]==[(a,t) for a,_,t in large]
        assert {i for _,i,_ in small} < {i for _,i,_ in large}
        for scale,seq,n in [("S",small,180),("L",large,900)]:
            count=len({i for _,i,_ in seq})
            assert len(seq)==4*STEPS and count==n
            assert {i for _,i,_ in seq}.isdisjoint({i for _,i,_ in validation()})
            info[f"{scale}-{seed}"]=dict(episodes=count,windows=len(seq),unique_windows=len(set(seq)),
                    tasks=dict(Counter(k for k,_,_ in seq)))
    return dict(episodes=len(sources),replacements=replaced,plans=info,
                motion_correct_at_12=hits,validation_windows=len(validation()),
                eval_scenes=len(SCENES),eval_speeds=dict(Counter(speed(i) for i in SCENES)))


@lru_cache(maxsize=10)
def episode(i):
    with np.load(ROOT/f"{i}.npz",allow_pickle=False) as f:
        return dict(f)


def example(adapter, key, mode):
    _,i,t=key
    d=episode(i)
    frames=d["frames"].tolist()
    pos=frames.index(t)
    old=frames.index(max(0,t-LAG))
    delta=visual_delta(d["overview"][old],d["overview"][pos],t>=LAG,mode)
    result=adapter.example(d,t+10,image_t=pos)
    if np.asarray(result[0].tokenized_prompt_mask)[:,-7:].any():
        raise ValueError("Motion prefix overlaps the prompt")
    return (*result,delta[None])


def protocol():
    return dict(arms=list(ARMS),seeds=list(SEEDS),steps=STEPS,lag=LAG,scenes=SCENES,
                data=digest(ROOT/"manifest.json"),v1=V1_HASH,base_data=V1_DATA,lr=1e-4,
                accumulation=4,initialization="frozen V1",validation=validation(),
                intervention="L1-zero",order="train four cells per seed then paired evaluation")
