"""Verify the production graph or load a local JAX pi05_base Orbax params directory."""
import argparse
from pathlib import Path

import flax.nnx as nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models.model import restore_params

from .model import RouteA, config


def checked_weights(template, supplied):
    target = flatten_dict(template)
    weights = flatten_dict(supplied)
    missing = [k for k in target.keys()-weights.keys() if not any("lora" in str(s) for s in k)]
    wrong = [k for k in target.keys() & weights.keys() if target[k].shape != weights[k].shape]
    if missing or wrong or weights.keys()-target.keys():
        raise ValueError(f"Checkpoint mismatch: missing={missing[:3]} wrong={wrong[:3]} "
                         f"extra={list(weights.keys()-target.keys())[:3]}")
    return unflatten_dict({k:v.astype(target[k].dtype, copy=False) for k,v in weights.items()})


def materialize(create, key, params):
    """Create only missing adapters. Keep the large backbone as a single shared set of arrays."""
    graph, state = nnx.split(nnx.eval_shape(create, key))
    template = state.to_pure_dict()
    loaded = flatten_dict(checked_weights(template, params))
    missing = sorted(flatten_dict(template).keys() - loaded.keys())
    for i, name in enumerate(missing):
        spec = flatten_dict(template)[name]
        if name[-1].endswith("lora_a"):
            loaded[name] = 0.01 * jax.random.normal(jax.random.fold_in(key, i), spec.shape, spec.dtype)
        elif name[-1].endswith("lora_b"):
            # Start with exactly zero residual, including for the reference without LoRA.
            loaded[name] = jnp.zeros(spec.shape, spec.dtype)
        else:
            raise ValueError(f"Unknown missing weight {name}")
    state.replace_by_pure_dict(unflatten_dict(jax.tree.map(jax.device_put, loaded)))
    return nnx.merge(graph, state)


def init(key, variant="D", params=None, small=False):
    cfg = config(small)
    base_key, aux_key = jax.random.split(key)
    base = cfg.create(base_key) if params is None else materialize(cfg.create, base_key, params)
    return RouteA(base, cfg, variant, aux_key)


def trainable(path, value):
    # Explicitly freeze the vision encoder and the non-LoRA parts of the base.
    return path[0] in ("physics", "response") or any("lora" in str(x) for x in path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--params", type=Path, help="local pi05_base/params")
    p.add_argument("--variant", choices=list("ABCD"), default="D")
    args = p.parse_args()
    key = jax.random.key(0)
    if args.params:
        weights = restore_params(args.params.resolve(), restore_type=np.ndarray)
        net = init(key, args.variant, weights)
    else:
        net = nnx.eval_shape(lambda k: init(k, args.variant), key)
    def count(tree):
        return sum(x.size for x in jax.tree.leaves(tree))
    total = nnx.state(net, nnx.Param)
    tuning = nnx.state(net, nnx.All(nnx.Param, trainable))
    print("mode", "loaded" if args.params else "shape-only", "total", count(total),
          "trainable", count(tuning), "groups", {k: count(v) for k,v in tuning.items()})


if __name__ == "__main__":
    main()
