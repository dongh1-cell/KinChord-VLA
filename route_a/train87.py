"""Phase 8.7. One matched six-task epoch per M1 seed and method."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
import optax

from . import fusion87 as model
from .build9b import ROOT
from .compare87 import METHODS, report
from .eval9 import Episode, TASKS, scenes, trajectory_id
from .motion_data import SEEDS, digest, write
from .pilot import load, save
from .prefix import restore
from .six9 import Six, inputs

STEPS = 1120
ACC = len(TASKS)


def read(path):
    return json.loads(path.read_bytes())


def protocol():
    files = {p.as_posix():digest(p) for p in inputs()}
    saved = {k.replace(chr(92),"/"):v for k,v in read(ROOT/"audit.json")["inputs"].items()}
    if saved!=files:
        raise ValueError("Audited inputs changed")
    ds = Six("train")
    orders = {}
    for seed in SEEDS:
        plan = ds.epoch(seed)
        if len(plan)!=STEPS*ACC:
            raise ValueError("Unbalanced epoch")
        orders[str(seed)] = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    return dict(inputs=files,methods=list(METHODS),
                m1={str(s):v for s,v in model.M1.items()},steps=STEPS,accumulation=ACC,plans=orders,
                tasks=list(TASKS),seeds=list(SEEDS),lr=1e-5,gate_lr=1e-3,
                validation_windows=840,scenes=len(scenes()),side_views=["push","insert"],
                simulations=3*len(SEEDS)*len(scenes()),version="87-six-v1")


def optimizer():
    return optax.chain(optax.clip_by_global_norm(1.),optax.adam(
        optax.warmup_cosine_decay_schedule(1e-6,1e-5,60,STEPS,1e-6)))


def update(tx,state,grads):
    p,opt = state
    g = jax.tree.map(lambda *xs:sum(xs)/len(xs),*grads)
    updates,opt = tx.update(g,opt,p)
    updates["gate"] *= 100
    return (optax.apply_updates(p,updates),opt),{k:optax.global_norm(v) for k,v in g.items()}


def validation(graph,p,fixed,key,batch,method):
    obs,a,h,y,valid,x = batch
    policy = nnx.merge(graph,p["att"],p["joint"],fixed)
    loss,pred = policy.expert.loss(key,obs,a,h,y,valid,train=False,
                                  extra_prefix=model.extra(policy,p,h,x,method))
    errors = jnp.where(valid[...,None],jnp.abs(y-pred),0.).mean(-1)
    return loss,errors[0],valid[0]


def validate(fn,p,fixed,ds):
    totals = {task:np.zeros((2,20)) for task in TASKS}
    losses = []
    for i,(name,t) in enumerate(ds.held_out()):
        value,errors,valid = fn(p,fixed,jax.random.fold_in(jax.random.key(87),i),ds.example(name,t))
        totals[ds.rows[name]["task"]] += np.stack((errors,valid))
        losses.append(float(value))
    assert len(losses)==840
    return dict(loss=float(np.mean(losses)),windows=len(losses),
                velocity_mae={task:{str(n):float(err[:n].sum()/valid[:n].sum()) for n in (1,4,12,20)}
                              for task,(err,valid) in totals.items()})


def train(folder,graph,initial,fixed,seed,method,train_ds,val_ds,status):
    if (folder/"trained.json").exists():
        return restore(folder,initial)
    tx = optimizer()
    grad = jax.jit(jax.value_and_grad(lambda p,f,k,b:model.loss(graph,p,f,k,b,method),has_aux=True))
    step_fn = jax.jit(lambda state,grads:update(tx,state,grads))
    val_fn = jax.jit(lambda p,f,k,b:validation(graph,p,f,k,b,method))
    plan = train_ds.epoch(seed)
    state = initial,tx.init(initial)
    resume = folder/"resume.npz"
    start = 0
    if resume.exists():
        start,state = load(resume,state)
    status("train",step=start)
    interval = int(os.environ.get("VLA_SAVE_INTERVAL","50"))
    offset = int(os.environ.get("VLA_SAVE_OFFSET","0"))
    if not 0 <= offset < interval:
        raise ValueError("Invalid checkpoint schedule")
    for step in range(start+1,STEPS+1):
        grads,losses = [],[]
        for i in range((step-1)*ACC,step*ACC):
            batch = train_ds.example(*plan[i])
            key = jax.random.fold_in(jax.random.key(seed),i)
            (value,_),g = grad(state[0],fixed,key,batch)
            grads.append(g)
            losses.append(value)
        state,norm = step_fn(state,grads)
        if step<=3 or step%25==0 or step==STEPS:
            norms = {k:float(v) for k,v in norm.items()}
            if method=="M1" and (norms["gate"] or norms["joint"]):
                raise ValueError("Baseline joint branch changed")
            status("train",step=step,loss=float(np.mean(losses)),gradient=norms,
                   gate=float(jnp.linalg.norm(state[0]["gate"])))
        if step==25+offset or (step>=interval and step%interval==offset) or step==STEPS:
            save(resume,step,state)
    p = state[0]
    changed = {k:any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(initial[k]),
              jax.tree.leaves(v),strict=True)) for k,v in p.items()}
    assert changed==dict(att=True,motion=True,joint=method!="M1",gate=method!="M1"),changed
    save(folder/"weights.npz",STEPS,p)
    n,p = load(folder/"weights.npz",initial)
    assert n==STEPS
    status("validation")
    scores = validate(val_fn,p,fixed,val_ds)
    write(folder/"trained.json",dict(step=n,sha256=digest(folder/"weights.npz"),
                                    validation=scores,updated=changed))
    return p


def evaluate(folder,graph,p,fixed,method,seed,ds,status):
    infer = jax.jit(lambda p,f,key,obs,h,x:model.sample(graph,p,f,key,obs,h,x,method))
    sha = read(folder/"trained.json")["sha256"]
    rows = []
    (folder/"eval").mkdir(exist_ok=True)
    for task in TASKS:
        engine = Episode(task)
        try:
            for i,(kind,g,b) in enumerate(scenes()):
                if kind!=task:
                    continue
                name = trajectory_id(task,g,b)
                target = folder/"eval"/(name+".json")
                if target.exists():
                    row = read(target)
                    assert (row["weights"],row["id"],row["method"],row["seed"])==(sha,name,method,seed)
                else:
                    def act(t,state,image,wrist,h,x,prompt):
                        adapter = ds.adapter(prompt)
                        obs = adapter.observe(state,image,wrist)
                        if np.asarray(obs.tokenized_prompt_mask)[0,-7:].any():
                            raise ValueError("Prompt overlaps motion slot")
                        hist = tuple(jnp.asarray(v[None]) for v in h)
                        key = jax.random.fold_in(jax.random.key(seed),i*100+t)
                        pred = infer(p,fixed,key,obs,hist,x[None])
                        return adapter.decode(pred[0],state)
                    row,d = engine.run(g,b,act)
                    row.update(method=method,seed=seed,weights=sha)
                    np.savez_compressed(target.with_suffix(".npz"),**d)
                    write(target,row)
                rows.append(row)
            status("evaluation",scenes=len(rows),success=sum(r["success"] for r in rows))
        finally:
            engine.close()
    write(folder/"results.json",rows)


def run_seed(run,seed,only=None):
    if only is not None and only not in METHODS:
        raise ValueError(only)
    graph,initial,fixed = model.initialize(seed)
    train_ds,val_ds = Six("train"),Six("val")
    # Verify the loaded model before committing to any updates.
    batch = val_ds.example("wipe_40_0",36)
    obs,_,h,_,_,x = batch
    ref = None
    for method in METHODS:
        forward = jax.jit(lambda p,f,o,h,x:model.sample(graph,p,f,jax.random.key(87),o,h,x,method))
        pred = np.asarray(forward(initial,fixed,obs,h,x))
        assert np.isfinite(pred).all()
        if ref is None:
            ref = pred
        np.testing.assert_allclose(pred,ref,atol=1e-5,rtol=0)
        forward.clear_cache()
    for method in METHODS:
        if only is not None and only!=method:
            continue
        folder = run/f"{method}_{seed}"
        folder.mkdir(exist_ok=True)
        def status(stage,**kwargs):
            row = dict(method=method,seed=seed,stage=stage,**kwargs)
            write((folder if only else run)/"status.json",row)
            print(json.dumps(row),flush=True)
        p = train(folder,graph,initial,fixed,seed,method,train_ds,val_ds,status)
        evaluate(folder,graph,p,fixed,method,seed,val_ds.air,status)
        if only:
            status("DONE")
        del p
        gc.collect()


def main(run,plan_only=False):
    cfg = protocol()
    if plan_only:
        print(json.dumps(cfg,indent=2))
        return
    if mj.__version__!="2.3.7" or jax.default_backend()!="gpu":
        raise RuntimeError("Expected the isolated GPU environment")
    if read(Path("outputs/ready87/plan.json"))!=cfg:
        raise ValueError("Different six-task sampling plan")
    for seed in SEEDS:
        if digest(Path("outputs/fusion86")/f"M1_{seed}/weights.npz")!=model.M1[seed]:
            raise ValueError(f"M1 input mismatch: {seed}")
    run.mkdir(parents=True,exist_ok=True)
    path = run/"protocol.json"
    if path.exists() and read(path)!=cfg:
        raise ValueError("Protocol changed")
    write(path,cfg)
    for seed in SEEDS:
        run_seed(run,seed)
        jax.clear_caches()
        gc.collect()
    report(run)
    write(run/"status.json",dict(stage="DONE"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--plan-only",action="store_true")
    main(**vars(parser.parse_args()))
