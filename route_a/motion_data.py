"""Phase 8.5. Shared sampling plan and sparse RGB export for fresh demonstrations."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from .data import feedback_features
from .environment import AliciaMPickPlaceEnv, action7_to_ctrl8, plan_expert_trajectory
from .moving import MovingTrayEnv, moving_expert, scenario

ROOT = Path("datasets/motion85")
SEEDS = (8501, 8502, 8503)
STEPS = 600
LAG = 4
TASKS = ("static", "moving")
BASE = {"static":180000, "moving":190000}
VAL = {"static":200000, "moving":210000}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def plan(seed, large):
    """Each pair of sizes shares task/anchor/noise at every update."""
    clock = np.random.default_rng(seed)
    size = 450 if large else 90
    streams = [np.random.default_rng([seed,k]) for k in range(4)]
    pools = [[] for _ in streams]
    def pick(k, task, t):
        if not pools[k]:
            pools[k] = streams[k].permutation(size).tolist()
        return (task, BASE[task]+pools[k].pop(), int(t))
    rows = []
    for j in range(STEPS):
        rows.append(pick(0,"static",clock.integers(108)))
        rows.append(pick(1,"moving",12))
        rows.append(pick(2,"moving",clock.integers(9,39)))
        task = TASKS[j%2]
        rows.append(pick(3,task,clock.integers(108)))
    return rows


def validation():
    return [(task,VAL[task]+j,t) for task,n in zip(TASKS,[20,40])
            for j in range(n) for t in (0,12,24,36,60,96)]


def required():
    frames = {}
    for keys in [plan(s,b) for s in SEEDS for b in (False,True)]+[validation()]:
        for task,i,t in keys:
            frames.setdefault((task,i),set()).update([max(0,t-LAG),t])
    return {key:sorted(values) for key,values in sorted(frames.items())}


def visual_delta(previous, current, available, mode="real"):
    """Causal image-plane motion probe at native resolution, no simulator inputs."""
    if not available:
        return np.zeros(4,np.float32)
    def centroid(image):
        r,g,b=image.astype(np.int16).transpose(2,0,1)
        y,x=np.where((r>100)&(r>2*g)&(r>2*b))
        return np.array([x.mean(),y.mean()]) if len(x)>=12 else None
    a,b=centroid(previous),centroid(current)
    if a is None or b is None:
        return np.array([0,0,1,0],np.float32)
    delta=np.clip((b-a)/3.,-2.,2.)
    if mode=="zero":
        delta[:]=0
    elif mode=="reverse":
        delta=-delta
    elif mode!="real":
        raise ValueError(mode)
    return np.array([*delta,1.,1.],np.float32)


def generate(env,renderer,task,i,frames):
    moving=task=="moving"
    obs=env.reset(i,history=10) if moving else env.reset(i)
    states=[obs["state"]]
    sent=[]
    for _ in range(10):
        u=np.r_[env.home_q6,980.]
        sent.append(u)
        states.append(env.step(u)["state"])
    commands=moving_expert(env) if moving else plan_expert_trajectory(env)
    assert len(commands)==108
    images={"overview":[],"wrist_d405":[]}
    for t,u in enumerate(commands):
        if t in frames:
            for view in images:
                renderer.update_scene(env.data,camera=view)
                images[view].append(renderer.render().copy())
        ctrl=action7_to_ctrl8(env.model,u)
        sent.append(np.r_[ctrl[:6],np.clip(u[6],0,1000)])
        states.append(env.step(u)["state"])
    if not env.evaluate()["success"]:
        return None
    speed,edges=feedback_features(env,states[:-1])
    return dict(source_seed=np.array(i),state=np.array(states),sent=np.array(sent),time=np.arange(119)*.05,
                qvel=speed,edges=edges.astype("f"),frames=np.array(frames),
                **{k:np.stack(v) for k,v in images.items()})


def check(d,frames):
    for k,shape in [("qvel",(118,6)),("edges",(118,6,6,4)),("sent",(118,7)),
                    ("state",(119,7)),("time",(119,))]:
        assert d[k].shape==shape and np.isfinite(d[k]).all()
    np.testing.assert_array_equal(d["frames"],frames)
    for k in ("overview","wrist_d405"):
        assert d[k].shape==(len(frames),240,320,3) and d[k].dtype==np.uint8


def build(run):
    assert mujoco.__version__=="2.3.7"
    ROOT.mkdir(parents=True,exist_ok=True)
    entries=[]
    specs=required()
    assert len(specs)==960
    assert not (ROOT/"manifest.json").exists()
    for task,env_type in zip(TASKS,[AliciaMPickPlaceEnv,MovingTrayEnv]):
        env=env_type(render=False)
        renderer=mujoco.Renderer(env.model,height=240,width=320)
        try:
            for (kind,i),frames in specs.items():
                if kind!=task:
                    continue
                target=ROOT/f"{i}.npz"
                if not target.exists():
                    for attempt in range(10):
                        candidate=i+1000000*attempt
                        if task=="moving":
                            block=candidate//4*4
                            candidate=next(j for j in range(block,block+4) if scenario(j)[2]==scenario(i)[2])
                        d=generate(env,renderer,task,candidate,frames)
                        if d is not None:
                            break
                        print("failed IK",task,i,candidate,flush=True)
                    if d is None:
                        raise RuntimeError(f"IK exhausted {i}")
                    check(d,frames)
                    tmp=target.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez(f,**d)
                    tmp.replace(target)
                with np.load(target,allow_pickle=False) as f:
                    d=dict(f)
                check(d,frames)
                entries.append(dict(seed=i,source_seed=int(d["source_seed"]),task=task,frames=frames,sha256=digest(target)))
                if len(entries)%20==0 or len(entries)==1:
                    print("generated",len(entries),len(specs),task,i,flush=True)
        finally:
            if hasattr(renderer,"close"):
                renderer.close()
            del renderer
            env.close()
    write(ROOT/"manifest.json",dict(episodes=entries,lag=LAG,seeds=SEEDS,steps=STEPS,
          source=digest(Path(__file__)),mujoco=mujoco.__version__))
    print("export verified",len(entries),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]))
