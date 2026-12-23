"""Evaluate a completed six-task v0.2 checkpoint with fresh causal observations."""
import argparse
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models.model import restore_params

from .eval9 import Episode, scenes, TASKS, BLOCK, W, trajectory_id
from .kinchord import batch, create, split
from .motion_data import digest, write
from .pilot import BASE
from .six9 import Six, inputs
from .train88 import load


def evaluate(root,output,partition,limit):
    cfg = json.loads((root/"config.json").read_bytes())
    physics = cfg.get("physics")
    if cfg.get("dataset","six")!="six" or (cfg.get("loads") and not physics):
        raise ValueError("Expected six-task velocity or KinChord Base run")
    files = {k.replace(chr(92),"/"):v for k,v in cfg["inputs"].items()}
    if any(files[p.as_posix()]!=digest(p) for p in inputs()):
        raise ValueError("Dataset differs from training")
    if digest(Path("route_a/kinchord.py"))!=cfg["source"]["kinchord.py"] or digest(
            Path("vendor/openpi/src/openpi/models/pi0.py"))!=cfg["source"]["pi0.py"]:
        raise ValueError("Model code differs from training")
    key = jax.random.key(cfg["seed"])
    if physics:
        from .joint89 import create_joint
        for p in [Path("route_a/joint89.py"),Path("route_a/dynamics.py")]:
            if digest(p)!=files[p.as_posix()]:
                raise ValueError("Joint architecture changed")
        if not cfg["tiny"] and digest(Path(physics))!=files[Path(physics).as_posix()]:
            raise ValueError("Wrong pretrained physics weights")
    def build(k,params):
        if cfg.get("pi05_base"):
            from .pi05_baseline import Pi05Baseline
            if digest(Path("route_a/pi05_baseline.py"))!=files["route_a/pi05_baseline.py"]:
                raise ValueError("Baseline code differs from training")
            return Pi05Baseline(k,params,cfg["tiny"])
        if physics:
            return create_joint(k,cfg["scope"],params,cfg["tiny"],physics)
        return create(k,cfg["scope"],params,small=cfg["tiny"])
    base = None
    if not cfg["tiny"]:
        if digest(BASE/"_METADATA")!=cfg["base"]:
            raise ValueError("Wrong base")
        if cfg["scope"]=="joint":
            base = restore_params(BASE.resolve(),restore_type=np.ndarray)
    if base is None:
        net = nnx.eval_shape(lambda k:build(k,None),key)
        graph,shapes,fixed = split(net,cfg["scope"])
        if cfg["tiny"] and cfg["scope"]=="joint":
            graph,shapes,fixed = split(build(key,None),"joint")
        else:
            if jax.tree.leaves(fixed):
                raise ValueError("Full snapshot requires all arrays")
            shapes = jax.tree.map(lambda s:jax.ShapeDtypeStruct(s.shape,s.dtype,
                       sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0])),shapes)
    else:
        graph,shapes,fixed = split(build(key,base),"joint")
    del base
    path = root/"best.zip"
    sha = digest(path)
    step,p = load(path,shapes)
    del shapes
    if step!=json.loads((root/"best.json").read_bytes())["step"] or sha!=digest(path):
        raise ValueError("Checkpoint changed")
    ds = Six("val")
    sensor = batch(ds.example(*ds.epoch(1)[0])).sensors
    @jax.jit
    def infer(p,fixed,k,o,h,x):
        return nnx.merge(graph,p,fixed).predict(k,o,h,x,sensor,
            use_joint=not cfg["direct_only"],steps=2 if cfg["tiny"] else 10)
    output.mkdir(parents=True,exist_ok=True)
    rows = []
    for task in TASKS:
        selected = [(i,g,b) for i,(name,g,b) in enumerate(scenes(partition)) if name==task]
        engine = Episode(task)
        try:
            for i,g,b in selected[:limit]:
                name = trajectory_id(task,g,b)
                file = output/(name+".json")
                if file.exists():
                    row = json.loads(file.read_bytes())
                    if row["weights"]!=sha or row["id"]!=name:
                        raise ValueError("Mixed results")
                else:
                    velocities,torques = [],[]
                    def act(t,state,image,wrist,h,x,prompt):
                        adapter = ds.air.adapter(prompt)
                        obs = adapter.observe(state,image,wrist)
                        if np.asarray(obs.tokenized_prompt_mask)[:,(-8 if physics else -7):].any():
                            raise ValueError("Prompt collision")
                        history = jnp.asarray(h) if physics else tuple(jnp.asarray(z[None]) for z in h)
                        y = infer(p,fixed,jax.random.fold_in(key,i*100+t),obs,history,x[None])
                        if "velocity" in y:
                            velocities.append(np.asarray(y["velocity"][0,:BLOCK]))
                        if physics:
                            torques.append(np.asarray(y["torque"][0,:BLOCK]))
                        return adapter.decode(y["actions"][0],state)
                    row,data = engine.run(g,b,act,physical=bool(physics))
                    if physics:
                        tau = data["actuator_nm"][W:]
                        data["predicted_torque"] = np.concatenate(torques)[:len(tau)]
                        row["actual_torque_mae_nm"] = float(np.abs(data["predicted_torque"]-tau).mean())
                    row.update(weights=sha,step=step)
                    if velocities:
                        actual = np.diff(data["state"][W:,:6],axis=0)/.05
                        pred = np.concatenate(velocities)[:len(actual)]
                        row.update(actual_velocity_mae=float(np.abs(pred-actual).mean()))
                        data["predicted_velocity"] = pred
                    np.savez_compressed(file.with_suffix(".npz"),**data)
                    write(file,row)
                rows.append(row)
        finally:
            engine.close()
    write(output/"results.json",rows)
    print(len(rows),sum(r["success"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--partition",choices=["val","test"],default="val")
    p.add_argument("--limit",type=int,default=20)
    evaluate(**vars(p.parse_args()))
