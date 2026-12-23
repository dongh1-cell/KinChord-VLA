"""Unmodified pi05 policy calls, with the shared six-task observation/action adapter."""
from dataclasses import replace
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from .model import config, RouteA
from .checkpoint import materialize


class Pi05Baseline(nnx.Module):
    def __init__(self, key, weights=None, small=False):
        cfg = replace(config(small), max_token_len=200)
        if not small:
            cfg = replace(cfg, action_expert_variant="gemma_300m", paligemma_variant="gemma_2b")
        k1, k2 = jax.random.split(key)
        base = cfg.create(k1) if weights is None else materialize(cfg.create, k1, weights)
        # Same parameter paths as joint89 for per-layer learning rates. A adds no modules.
        self.expert = RouteA(base, cfg, "A", k2)
        self.eval()

    def loss(self, key, b, **_):
        fm = self.expert.base.compute_loss(key, b.obs, b.actions, train=False)
        action = jnp.where(b.valid, fm, 0.).sum() / b.valid.sum()
        return action, dict(action=action)

    def predict(self, key, obs, history, motion, sensors, *, steps=10, **_):
        actions = self.expert.base.sample_actions(key, obs, num_steps=steps)
        return dict(actions=actions[..., :7])
