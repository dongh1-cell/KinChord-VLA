"""Optional simulator supervision: arm actuator torques and causal inertia features."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from .eval9 import Episode, specs, TASKS, W, A, B, a
from .motion_data import digest, write
from .environment import action7_to_ctrl8


def replay(engine, group, branch, path):
    """Strict replay. Preserve original data, add one file per trajectory."""
    with np.load(path,allow_pickle=False) as f:
        sent,state,qpos = f["sent"],f["state"],f["qpos"]
    env = engine.env
    spec = specs(engine.task,group,branch)
    engine.start(spec)
    m,d = env.model,env.data
    mass = np.empty((m.nv,m.nv))
    torque,dynamics = [],[]
    velocity = np.diff(state[:,:6],axis=0)/.05
    for i,u in enumerate(sent):
        env.cues(max(0,i-W),spec["path"])
        mj.mj_forward(m,d)
        np.testing.assert_allclose(d.qpos,qpos[i],atol=1e-6,rtol=0)
        mj.mj_fullM(m,mass,d.qM)
        inertia = mass[:6,:6].copy()
        acc = (velocity[i-1]-velocity[i-2])/.05 if i>=2 else np.zeros(6)
        dynamics.append(np.stack([inertia,inertia*acc[None,:]],axis=-1))
        samples = []
        d.ctrl[:] = action7_to_ctrl8(m,u)
        for _ in range(env.substeps):
            mj.mj_step(m,d)
            samples.append(d.qfrc_actuator[:6].copy())
        if len(samples)!=25:
            raise ValueError("Expected 500Hz feedback")
        torque.append(np.mean(samples,axis=0))
    np.testing.assert_allclose(d.qpos,qpos[-1],atol=1e-6,rtol=0)
    tau,dyn = np.asarray(torque,np.float32),np.asarray(dynamics,np.float32)
    if not np.isfinite(tau).all() or not np.isfinite(dyn).all():
        raise ValueError(path)
    return dict(interval_nm=tau,dynamics=dyn,parent=np.array(digest(path)))


def attach(example,file,t,parent):
    """Interval i covers [i,i+1). First target is t, last history interval is t-1."""
    if len(example.actions)!=1 or t<10:
        raise ValueError("Attach to one warmed-up example before collation")
    with np.load(file,allow_pickle=False) as f:
        if str(f["parent"])!=parent:
            raise ValueError("Trajectory digest mismatch")
        tau,dyn = f["interval_nm"],f["dynamics"]
    hist = tau[None,t-8:t]
    edge = dyn[None,t-7:t+1]
    future = np.zeros_like(example.targets.torque)
    n = min(20,len(tau)-t)
    if n<=0 or not np.array_equal(example.valid[0],np.arange(20)<n):
        raise ValueError("Expected exactly aligned labels")
    future[0,:n] = tau[t:t+n]
    valid = np.broadcast_to(np.asarray(example.valid)[...,None],future.shape)
    return example._replace(sensors=example.sensors._replace(
        torque=hist,torque_ok=np.isfinite(hist),dynamics=edge,dynamics_ok=np.isfinite(edge)),
        targets=example.targets._replace(torque=future,torque_ok=valid))


def build(out,groups):
    if mj.__version__!="2.3.7" or not 1<=groups<=50:
        raise ValueError("Use replay environment and groups 1..50")
    out.mkdir(exist_ok=True,parents=True)
    files = {}
    for task in TASKS:
        engine = Episode(task,render=False)
        try:
            for g in range(groups):
                for b in range(4):
                    name = f"{task}_{g:02}_{b}.npz"
                    path = (A if task in a.TASKS else B)/name
                    if (out/name).is_file():
                        with np.load(out/name,allow_pickle=False) as prev:
                            if (str(prev["parent"])==digest(path)
                                    and prev["interval_nm"].shape==(90,6)
                                    and prev["dynamics"].shape==(90,6,6,2)):
                                files[name]=digest(out/name)
                                continue
                    data = replay(engine,g,b,path)
                    tmp = out/(name+".tmp")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f,**data)
                    tmp.replace(out/name)
                    files[name]=digest(out/name)
            print(task,len(files),flush=True)
        finally:
            engine.close()
    write(out/"index.json",dict(version="actuator_mean_500hz_v1",files=files))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--groups",type=int,default=50)
    build(**vars(p.parse_args()))
