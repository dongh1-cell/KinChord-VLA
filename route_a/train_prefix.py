"""Fit the joint projector, then independently tune VLM attention in matched arms."""
import argparse
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import numpy as np
import optax

from .dataset import Dataset
from .pilot import DATA, digest, load, save, write_json
from .prefix import SOURCE, restore, setup

BATCH = 4


def datasets(alicia_d=False, zero_edges=False):
    if alicia_d:
        from .alicia_d import AliciaD, DEFAULT
        verified = json.loads((DEFAULT/"audit.json").read_bytes())
        if verified["manifest_sha256"] != digest(DEFAULT/"manifest.json"):
            raise ValueError("Recheck the Phase 9 export")
        return (AliciaD("train",zero_edges=zero_edges),
                AliciaD("validation",zero_edges=zero_edges))
    if zero_edges:
        raise ValueError("--zero-edges requires --alicia-d")
    return Dataset(DATA,"train"), Dataset(DATA,"validation")


def transfer_v4(folder, template, source_hash, public_hash):
    cfg = json.loads((folder/"config.json").read_bytes())
    if cfg["arm"]!="V4" or cfg["dataset"]!=public_hash or cfg["source"]!=source_hash:
        raise ValueError("Expected Alicia-D V4 trained from the same Phase 4 expert")
    return restore(folder,template)


def train(run, arm, steps, quick=False, stop=None, alicia_d=False, zero_edges=False,
          init_alicia_v4=None):
    if init_alicia_v4 and (arm!="V4" or alicia_d):
        raise ValueError("Use --init-alicia-v4 for the Alicia-M V4 adaptation only")
    train_ds, val_ds = datasets(alicia_d,zero_edges)
    dataset_hash = digest(train_ds.root/"manifest.json")
    if arm in ("V2","V3"):
        cfg = json.loads((run/"V4"/"config.json").read_text())
        if cfg["dataset"] != dataset_hash or cfg.get("zero_edges",False)!=zero_edges:
            raise ValueError("Projector and training dataset differ")
    folder = run/arm
    folder.mkdir(parents=True, exist_ok=True)
    graph, initial, fixed = setup(run, arm)
    source_hash = digest(SOURCE/"weights.npz")
    if init_alicia_v4:
        from .alicia_d import DEFAULT
        initial = transfer_v4(init_alicia_v4,initial,source_hash,digest(DEFAULT/"manifest.json"))
    alignment = arm == "V4"
    peak = 1e-4 if alignment else 1e-5
    schedule = optax.warmup_cosine_decay_schedule(peak/10, peak, min(100,max(1,steps//10)),
                                                  steps, peak/10)
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=1e-4))
    seed = 6042 if alignment else 7042
    config = dict(arm=arm, seed=seed, steps=steps, microbatch=1, accumulation=BATCH,
                  peak_lr=peak, source=source_hash, quick=quick,
                  projector=digest(run/"V4"/"weights.npz") if arm in ("V2","V3") else None,
                  dataset=dataset_hash,
                  count=sum(x.size for x in jax.tree.leaves(initial)))
    if zero_edges:
        config["zero_edges"] = True
    if init_alicia_v4:
        config["init_alicia_v4"] = digest(init_alicia_v4/"weights.npz")
    path = folder/"config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Resume protocol changed")
    write_json(path, config)
    resume = folder/"resume.npz"
    state = initial, tx.init(initial)
    start = 0
    if resume.exists():
        start, state = load(resume, state)
        print("resume", start, flush=True)

    def objective(p, frozen, key, batch):
        return nnx.merge(graph,p,frozen).loss(key,batch,arm,True)

    gradient = jax.jit(jax.value_and_grad(objective, has_aux=True))

    @jax.jit
    def apply(state, grads):
        params, opt = state
        mean_grad = jax.tree.map(lambda *xs: sum(xs)/BATCH, *grads)
        changes, opt = tx.update(mean_grad,opt,params)
        stats = {"gradient":optax.global_norm(mean_grad)}
        if alignment:
            stats.update(edge_grad=optax.global_norm(mean_grad.encoder.edge),
                         projection_grad=optax.global_norm(mean_grad.project))
        return (optax.apply_updates(params,changes),opt), stats

    @jax.jit
    def validate(p, frozen, key, batch):
        return nnx.merge(graph,p,frozen).loss(key,batch,arm,False)[1]

    def record(row):
        line = json.dumps(row, allow_nan=False)
        print(line,flush=True)
        with (folder/"progress.jsonl").open("a") as f:
            f.write(line+"\n")
        write_json(folder/"status.json",row)

    order = np.random.default_rng(seed).permutation(len(train_ds))
    if steps*BATCH > len(order):
        raise ValueError("Schedule exceeds one pass")
    end = min(steps,stop or steps)
    begin = time.monotonic()
    for i in range(start,end):
        grads, metrics = [], []
        for j in range(BATCH):
            index = BATCH*i+j
            key = jax.random.fold_in(jax.random.key(seed),index)
            (loss, stats), grad = gradient(state[0],fixed,key,train_ds[order[index]])
            metrics.append(dict(loss=loss,**stats))
            grads.append(grad)
        state, diagnostics = apply(state,grads)
        step = i+1
        if step <= start+3 or step % 25 == 0 or step == end:
            scores = {k:float(np.mean([float(row[k]) for row in metrics])) for k in metrics[0]}
            scores.update({k:float(v) for k,v in diagnostics.items()})
            record(dict(arm=arm,step=step,**scores,seconds=round(time.monotonic()-begin,3),
                        peak=jax.devices()[0].memory_stats().get("peak_bytes_in_use")))
        if step == 25 or step % 100 == 0 or step == end:
            save(resume,step,state)
            print("saved",arm,step,flush=True)
    if end < steps:
        return
    save(folder/"weights.npz", steps, state[0])
    saved_step, p = load(folder/"weights.npz",initial)
    if saved_step != steps or not all(np.array_equal(a,b) for a,b in zip(
            jax.tree.leaves(p),jax.tree.leaves(state[0]),strict=True)):
        raise ValueError("Weight readback failed")
    if all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(p),jax.tree.leaves(initial),strict=True)):
        raise ValueError("No parameter update")
    totals = {}
    count = 0
    indices = np.random.default_rng(2026).permutation(len(val_ds))
    if quick:
        indices = indices[:8]
    # Same validation batches and flow times as the Phase 4 D checkpoint.
    for i in range(0,len(indices),BATCH):
        batch = val_ds.batch(indices[i:i+BATCH])
        n = int(batch[-1].sum())
        stats = validate(p,fixed,jax.random.key(i),batch)
        for k,v in stats.items():
            totals[k] = totals.get(k,0.)+float(v)*n
        count += n
    result = dict(step=steps, windows=len(indices), validation={k:v/count for k,v in totals.items()},
                  sha256=digest(folder/"weights.npz"))
    write_json(folder/"trained.json",result)
    print("verified",arm,result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("arm",choices=["V4","V1","V2","V3"])
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--alicia-d",action="store_true",help="Use the Phase 9 transfer_v1 export")
    parser.add_argument("--zero-edges",action="store_true",help="Zero Alicia-D geometry channels")
    parser.add_argument("--init-alicia-v4",type=Path,help="Alicia-D V4 folder for Alicia-M adaptation")
    parser.add_argument("--stop",type=int)
    train(**vars(parser.parse_args()))
