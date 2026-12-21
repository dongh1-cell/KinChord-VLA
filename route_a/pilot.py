"""Phase 4. Frozen VLM, action-expert LoRA and the selected Route A branches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models.model import restore_params

from .checkpoint import init
from .dataset import Dataset

DATA = Path("datasets/alicia_v1")
BASE = Path(os.environ.get("VLA_BASE_PARAMS", "weights/pi05_base/params"))
EXPERT = {"q_einsum_1", "kv_einsum_1", "attn_vec_einsum_1", "mlp_1"}


def selected(path, value):
    if path[0] in ("physics", "response"):
        return True
    return path[0] == "base" and "lora" in str(path[-1]) and bool(EXPERT.intersection(path))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def create(variant, seed):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Expected the 5090 training device")
    host = restore_params(BASE.resolve(), restore_type=np.ndarray)
    model = init(jax.random.key(seed), variant, jax.device_put(host))
    del host
    graph, params, frozen = nnx.split(model, nnx.All(nnx.Param, selected), ...)
    leaves = flatten_dict(params.to_pure_dict())
    names = ["/".join(k) for k in leaves if k[0] == "base"]
    if len(names) != 10 or any(not EXPERT.intersection(k) for k in leaves if k[0] == "base"):
        raise ValueError(f"Unexpected action expert tree {names}")
    groups = {k: sum(x.size for x in jax.tree.leaves(v)) for k, v in params.items()}
    fingerprint = hashlib.sha256()
    for x in jax.tree.leaves(params["base"]):
        fingerprint.update(np.asarray(x).tobytes())
    info = dict(action_lora=names, trainable=groups, initial_lora=fingerprint.hexdigest())
    print("parameters", info, flush=True)
    return graph, params, frozen, info


def save(path, step, tree):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, step=step, *jax.device_get(jax.tree.leaves(tree)))
    tmp.replace(path)


def load(path, template):
    leaves, structure = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(leaves) + 1:
            raise ValueError("Checkpoint size mismatch")
        arrays = []
        for i, expected in enumerate(leaves):
            value = f[f"arr_{i}"]
            if value.shape != expected.shape or value.dtype != expected.dtype:
                raise ValueError(f"Checkpoint mismatch at leaf {i}")
            arrays.append(jax.device_put(value))
        return int(f["step"]), structure.unflatten(arrays)


def train(args):
    out = args.run / args.variant
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset(DATA, "train")
    val = Dataset(DATA, "validation")
    seed, steps, bs = args.seed, args.steps, args.batch
    graph, initial, frozen, info = create(args.variant, seed)
    warmup = min(150, max(1, steps//10))
    schedule = optax.warmup_cosine_decay_schedule(1e-5, 1e-4, warmup, steps, 1e-5)
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=1e-4))
    config = dict(variant=args.variant, seed=seed, steps=steps, batch=bs,
                  warmup=warmup, peak_lr=1e-4, dataset=digest(DATA/"manifest.json"),
                  base=digest(BASE/"_METADATA"), vlm_frozen=True, **info)
    config_path = out/"config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Use a new run for changed settings")
    write_json(config_path, config)
    checkpoint = out/"resume.npz"
    state = (initial, tx.init(initial))
    start = 0
    if checkpoint.exists():
        start, state = load(checkpoint, state)
        print("resumed", start, flush=True)

    def loss(p, fixed, key, batch, training):
        model = nnx.merge(graph, p, fixed)
        return model.loss(key, *batch, train=training, metrics=True)

    @jax.jit
    def update(state, fixed, key, batch):
        p, opt = state
        (value, stats), grad = jax.value_and_grad(loss, has_aux=True)(p, fixed, key, batch, True)
        changes, opt = tx.update(grad, opt, p)
        p = optax.apply_updates(p, changes)
        stats.update(loss=value, grad=optax.global_norm(grad), expert_grad=optax.global_norm(grad["base"]))
        if "physics" in p:
            stats.update(gate=p.physics.gate.value, edge_grad=optax.global_norm(grad.physics.edge))
        if "response" in p:
            stats["response_grad"] = optax.global_norm(grad.response)
        return (p, opt), stats

    @jax.jit
    def validate(p, fixed, key, batch):
        return loss(p, fixed, key, batch, False)[1]

    def record(kind, step, metrics, **extra):
        row = dict(kind=kind, step=step, **{k:float(x) for k,x in metrics.items()}, **extra)
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (out/"progress.jsonl").open("a") as stream:
            stream.write(line+"\n")
        write_json(out/"status.json", row)

    order = None
    per_epoch = len(ds)//bs
    start_time = time.monotonic()
    stop = min(steps, args.stop or steps)
    for i in range(start, stop):
        epoch, offset = divmod(i, per_epoch)
        if order is None or offset == 0:
            order = np.random.default_rng([seed, epoch]).permutation(len(ds))
        ids = order[offset*bs:(offset+1)*bs]
        key = jax.random.fold_in(jax.random.key(seed+1), i)
        state, metrics = update(state, frozen, key, ds.batch(ids))
        step = i+1
        if step <= start+3 or step % 25 == 0 or step == stop:
            jax.block_until_ready(metrics)
            record("train", step, metrics, seconds=round(time.monotonic()-start_time, 3),
                   peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"))
        if step == 50 or step % 250 == 0 or step == stop:
            if not np.isfinite(float(metrics["grad"])):
                raise FloatingPointError("invalid gradient")
            save(checkpoint, step, state)
            print("saved", step, flush=True)
    if stop != steps:
        return
    params = state[0]
    save(out/"weights.npz", steps, params)
    restored_step, restored = load(out/"weights.npz", initial)
    if restored_step != steps or not all(np.array_equal(a,b) for a,b in zip(
            jax.tree.leaves(params), jax.tree.leaves(restored), strict=True)):
        raise ValueError("Adapter readback failed")
    if all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(initial.base),
                                              jax.tree.leaves(params.base), strict=True)):
        raise ValueError("No expert update")
    totals = {}
    count = 0
    samples = len(val) if args.full else 4*bs
    indices = np.random.default_rng(2026).permutation(len(val))[:samples]
    for i in range(0, samples, bs):
        batch = val.batch(indices[i:i+bs])
        weight = int(batch[-1].sum())
        stats = validate(restored, frozen, jax.random.key(i), batch)
        for name, x in stats.items():
            totals[name] = totals.get(name,0.) + float(x)*weight
        count += weight
    scores = {k:v/count for k,v in totals.items()}
    record("validation", steps, scores, windows=samples, targets=count)
    write_json(out/"trained.json", dict(step=steps, validation=scores, windows=samples,
                                       sha256=digest(out/"weights.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("variant", choices=list("ABCD"))
    parser.add_argument("--steps", type=int, default=4860)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--full", action="store_true")
    train(parser.parse_args())
