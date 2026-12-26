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


def evaluate(root,output,partition,limit,mode="intact",rollout_seed=None):
    cfg = json.loads((root/"config.json").read_bytes())
    physics = cfg.get("physics")
    fair = cfg.get("fair_joint32",False)
    if fair and (mode!="intact" or not physics or cfg.get("pi05_base") or cfg.get("control_seven")
                 or cfg["scope"]!="full" or cfg["direct_only"]):
        raise ValueError("Fair joint32 requires native 32-channel sampling without legacy interventions")
    if mode!="intact" and (not physics or cfg["direct_only"] or partition!="val"):
        raise ValueError("Interventions require an intact joint policy on validation scenes")
    drag = cfg.get("dataset")=="drag92"
    study = cfg.get("dataset")=="smooth93" or cfg.get("windows93",False)
    paired = cfg.get("dataset")=="feedback92" or drag or study
    if cfg.get("dataset","six") not in ("six","feedback92","drag92","smooth93") or (cfg.get("loads") and not physics):
        raise ValueError("Expected six-task velocity or KinChord Base run")
    if paired:
        import mujoco
        from functools import partial
        from .dataset92 import Deployment92, Feedback92, ROOT, DRAG_ROOT, inputs92, scenes92
        if study:
            from .dataset93 import Windows93,Deployment93,directory,sources as inputs92
        folder = Path(cfg.get("feedback_root",directory(cfg["dataset"]) if study else DRAG_ROOT if drag else ROOT))
        if mode!="intact" or not (fair or cfg.get("pi05_base")) or cfg.get("control_seven"):
            raise ValueError("Expected a native feedback92 run")
        if mujoco.__version__!="2.3.7" and not cfg["tiny"]:
            raise ValueError("Use MuJoCo 2.3.7 to reproduce feedback92")
        scene_list, engine_cls = scenes92(partition,drag), partial(Deployment93 if study else Deployment92,drag=drag)
    else:
        scene_list, engine_cls = scenes(partition), Episode
    if limit is None:
        limit = 60 if drag else 40 if paired else 20
    files = {k.replace(chr(92),"/"):v for k,v in cfg["inputs"].items()}
    if cfg.get("physics93"):
        extra = Path(cfg["physics93"])
        if digest(extra)!=files[extra.as_posix()]:
            raise ValueError("Different physical adapter")
    if fair:
        from .fair91 import FairJoint, SOURCES
        for name in SOURCES:
            path = Path("route_a")/(name+".py")
            if digest(path)!=files[path.as_posix()]:
                raise ValueError(f"Fair joint32 contract changed: {name}")
    if any(files[p.as_posix()]!=digest(p) for p in (inputs92(folder,drag) if paired else inputs())):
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
        if cfg.get("shape93") or cfg.get("physics93"):
            from .learn93 import SmoothJoint
            return SmoothJoint(k,params,cfg["tiny"],physics,cfg.get("physics93"),shape=cfg.get("shape93",False))
        if fair:
            return FairJoint(k,params,cfg["tiny"],physics)
        if cfg.get("pi05_base"):
            from .pi05_baseline import Pi05Baseline
            if digest(Path("route_a/pi05_baseline.py"))!=files["route_a/pi05_baseline.py"]:
                raise ValueError("Baseline code differs from training")
            if cfg.get("control_seven"):
                from .control90 import SevenControl
                src = Path("route_a/control90.py")
                if digest(src)!=files[src.as_posix()]:
                    raise ValueError("Seven-channel control changed")
                return SevenControl(k,params,cfg["tiny"])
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
    ds = (Windows93("val",folder,cfg["dataset"]) if study else
          Feedback92("val",folder,drag) if paired else Six("val",visual_motion=not fair))
    warmup = getattr(ds,"warmup",W)
    sensor = batch(ds.example(*ds.epoch(1)[0])).sensors
    rollout_seed = cfg["seed"] if rollout_seed is None else rollout_seed
    sample_key = jax.random.key(rollout_seed)
    if mode!="intact":
        from .intervene90 import donor, intervene
    @jax.jit
    def infer(p,fixed,k,o,h,x):
        model = nnx.merge(graph,p,fixed)
        if mode!="intact":
            return intervene(model,mode,k,o,h,x,2 if cfg["tiny"] else 10)
        return model.predict(k,o,h,x,sensor,
            use_joint=not cfg["direct_only"],steps=2 if cfg["tiny"] else 10)
    output.mkdir(parents=True,exist_ok=True)
    identity = dict(mode=mode,rollout_seed=rollout_seed,partition=partition,weights=sha,
                    config=digest(root/"config.json"), evaluator=digest(Path(__file__)))
    if mode!="intact":
        identity["interventions"]=digest(Path("route_a/intervene90.py"))
    if paired:
        identity.update(dataset=cfg["dataset"],mujoco=mujoco.__version__,paired_noise=True)
    receipt = output/"protocol.json"
    if receipt.exists():
        if json.loads(receipt.read_bytes())!=identity:
            raise ValueError("Use a different directory for each evaluation protocol")
    elif any(output.glob("*.json")):
        raise ValueError("Previous results lack a protocol, use an empty directory")
    else:
        write(receipt,identity)
    rows = []
    factor = 3 if drag else 2 if paired else 1
    for task in getattr(ds,"tasks",TASKS):
        selected = [(i//factor,g,b) for i,(name,g,b) in enumerate(scene_list) if name==task]
        engine = engine_cls(task)
        try:
            for i,g,b in selected[:limit]:
                name = trajectory_id(task,g,b)
                file = output/(name+".json")
                if file.exists():
                    row = json.loads(file.read_bytes())
                    if row["weights"]!=sha or row["id"]!=name:
                        raise ValueError("Mixed results")
                else:
                    velocities,torques,accel,contact = [],[],[],[]
                    def act(t,state,image,wrist,h,x,prompt):
                        adapter = ds.air.adapter(prompt)
                        obs = adapter.observe(state,image,wrist)
                        if np.asarray(obs.tokenized_prompt_mask)[:,(-8 if physics and not fair else -7):].any():
                            raise ValueError("Prompt collision")
                        history = jnp.asarray(h) if physics else tuple(jnp.asarray(z[None]) for z in h)
                        if mode=="swap_history":
                            history = jnp.asarray(donor(ds,cfg,task,g,b,t+W))
                        y = infer(p,fixed,jax.random.fold_in(sample_key,i*100+t),obs,history,x[None])
                        if "velocity" in y:
                            velocities.append(np.asarray(y["velocity"][0,:BLOCK]))
                        if "torque" in y:
                            torques.append(np.asarray(y["torque"][0,:BLOCK]))
                        if "acceleration" in y:
                            accel.append(np.asarray(y["acceleration"][0,:BLOCK]))
                        if "contact" in y:
                            contact.append(np.asarray(y["contact"][0,:BLOCK]))
                        return adapter.decode(y["actions"][0],state)
                    row,data = engine.run(g,b,act,physical=bool(physics),visual_motion=not (fair or paired))
                    if torques:
                        tau = data["actuator_nm"][warmup:]
                        data["predicted_torque"] = np.concatenate(torques)[:len(tau)]
                        row["actual_torque_mae_nm"] = float(np.abs(data["predicted_torque"]-tau).mean())
                    row.update(weights=sha,step=step,mode=mode,rollout_seed=rollout_seed)
                    if velocities:
                        actual = np.diff(data["state"][warmup:,:6],axis=0)/.05
                        if accel:
                            av = np.diff(data["state"][warmup-1:,:6],n=2,axis=0)/.05**2
                            data["predicted_acceleration"] = np.concatenate(accel)[:len(actual)]
                            row["acceleration_mae"] = float(abs(data["predicted_acceleration"]-av).mean())
                        if contact and task in ("drawer","wipe","insert"):
                            label=data["force500"][warmup*25:,0].reshape(-1,25).mean(1)>.01
                            prob=np.concatenate(contact)[:len(label)]
                            data["predicted_contact"]=prob
                            row["contact_brier"]=float(np.mean((prob-label)**2))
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
    from .intervene90 import MODES
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--partition",choices=["val","test"],default="val")
    p.add_argument("--limit",type=int)
    p.add_argument("--mode",choices=MODES,default="intact")
    p.add_argument("--rollout-seed",type=int)
    evaluate(**vars(p.parse_args()))
