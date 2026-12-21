"""Joint tokens in the bidirectional Pi05 prefix. Keep the D expert path independent."""
import json
from pathlib import Path

import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
from openpi.models import gemma

from .model import JointFeatures, config
from .pilot import BASE, DATA, create, digest, load

SOURCE = Path("outputs/action45_s42/D")
ATTENTION = {"q_einsum", "kv_einsum", "attn_vec_einsum"}


class PrefixPolicy(nnx.Module):
    def __init__(self, expert, key, width):
        self.expert = expert
        rngs = nnx.Rngs(key)
        # Copy the trained features once. Prefix updates cannot change the direct path.
        self.encoder = JointFeatures(rngs)
        for name in ("node", "edge", "temporal"):
            nnx.update(getattr(self.encoder, name), nnx.state(getattr(expert.physics, name)))
        self.norm = nnx.LayerNorm(64, rngs=rngs)
        self.hidden = nnx.Linear(64, 512, rngs=rngs)
        self.project = nnx.Linear(512, width, rngs=rngs)

    def tokens(self, history, masked=False):
        h = self.encoder.encode(history)
        tokens = self.project(jax.nn.gelu(self.hidden(self.norm(h))))
        valid = jnp.any(history[-1], axis=1, keepdims=True)
        return tokens, jnp.broadcast_to(valid & jnp.logical_not(masked), tokens.shape[:2])

    def loss(self, key, batch, arm, train):
        obs, actions, history, velocity, mask = batch
        extra = None if arm in ("V0", "V1") else (*self.tokens(history), "reserved")
        return self.expert.loss(key, obs, actions, history, velocity, mask, train=train,
                                extra_prefix=extra, direct=arm != "V2", metrics=True)

    def sample(self, key, obs, history, arm, prefix_history=None, steps=10):
        extra = None
        if arm not in ("V0", "V1", "V3-off"):
            tokens = self.tokens(history if prefix_history is None else prefix_history,
                                 masked=arm == "masked")
            extra = (*tokens, "reserved")
        return self.expert.sample(key, obs, history, direct=arm != "V2",
                                  extra_prefix=extra, num_steps=steps)


def prefix_params(path, value):
    return path[0] in ("encoder", "norm", "hidden", "project")


def attention_params(path, value):
    return (path[:2] == ("expert", "base") and path[-1] in ("lora_a","lora_b")
            and path[-2] in ATTENTION)


def restore(folder, template):
    receipt = json.loads((folder/"trained.json").read_text())
    if digest(folder/"weights.npz") != receipt["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch in {folder}")
    step, weights = load(folder/"weights.npz", template)
    if step != receipt["step"]:
        raise ValueError("Training length mismatch")
    return weights


def setup(run, arm):
    source_cfg = json.loads((SOURCE/"config.json").read_text())
    if (source_cfg["dataset"] != digest(DATA/"manifest.json") or
            source_cfg["base"] != digest(BASE/"_METADATA") or source_cfg["variant"] != "D"):
        raise ValueError("Wrong Phase 4 initialization")
    graph, initial, frozen, meta = create("D", source_cfg["seed"])
    if meta["initial_lora"] != source_cfg["initial_lora"]:
        raise ValueError("LoRA structure changed")
    expert = nnx.merge(graph, restore(SOURCE, initial), frozen)
    width = gemma.get_config(config().paligemma_variant).width
    model = PrefixPolicy(expert, jax.random.key(6042), width)
    if arm in ("V2","V3"):
        template = nnx.state(model, nnx.All(nnx.Param, prefix_params))
        nnx.update(model, restore(run/"V4", template))
    select = prefix_params if arm in ("V0","V4") else attention_params
    graph, params, fixed = nnx.split(model, nnx.All(nnx.Param, select), ...)
    paths = flatten_dict(params.to_pure_dict())
    if select is attention_params and len(paths) != 6:
        raise ValueError(f"Unexpected VLM LoRA selection {list(paths)}")
    count = sum(x.size for x in paths.values())
    print(arm, "trainable", count, ["/".join(p) for p in paths], flush=True)
    return graph, params, fixed
