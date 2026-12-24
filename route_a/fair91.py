"""KinChord with native pi05 flow and only the seven proprioceptive prefix tokens."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from .dynamics import KinChordEncoder, prepare
from .joint89 import Joint, physical_params
from .kinchord import regression
from .model import config
from .pi05_baseline import Pi05Baseline

SOURCES = ("fair91", "pi05_baseline", "model", "data", "inputs", "six9", "dataset9a", "eval9", "score9")


class FairJoint(Joint):
    def __init__(self, key, weights, small, path):
        # Identical backbone construction and pretrained parameter loading to the reference.
        base = Pi05Baseline(key, weights, small).expert.base
        cfg = replace(config(small), max_token_len=200)
        if not small:
            cfg = replace(cfg, action_expert_variant="gemma_300m", paligemma_variant="gemma_2b")
        super().__init__(base, cfg, jax.random.split(key)[1], physical_params(path, small), small)
        # Preserve the RNG sequence for shared joint02 projections. Remove both unused
        # layers before NNX graph capture, optimizer allocation and checkpointing.
        del self.motion_in
        del self.motion_out
        self.eval()

    def encode(self, h, motion=None, use_joint=True):
        del motion
        b = len(h)
        x = prepare(jnp.pad(h, ((0,0),(0,20),(0,0))), jnp.zeros((b,32,6),bool), jnp.ones(b,bool))
        z, _ = KinChordEncoder(*self.dims).apply(self.weights("encoder"), x.nodes, x.edges)
        z = z.astype(jnp.float32)
        prefix = (self.project(z), jnp.full((b,7), use_joint), "reserved")

        def cond(tokens):
            attn = jax.nn.softmax(self.query(tokens) @ z.swapaxes(-1,-2) / z.shape[-1]**.5, axis=-1)
            return tokens + (self.gate.value*self.inject(attn @ z)).astype(tokens.dtype)
        return prefix, cond, z

    def loss(self, key, b, *, use_joint=True, torque_weight=.03):
        prefix, cond, z = self.encode(b.history, use_joint=use_joint)
        fm, hidden, time = self.expert.base.compute_loss(
            key, b.obs, b.actions, train=False, condition=cond, extra_prefix=prefix, return_hidden=True)
        action = jnp.where(b.valid, fm, 0.).sum()/b.valid.sum()
        v, tau = self.respond(z, b.history, b.actions, hidden)
        y = b.targets
        speed = regression(v, y.velocity, y.velocity_ok & b.valid[...,None], time)
        torque = regression(tau, y.torque, y.torque_ok & b.valid[...,None], time)
        return action + .1*speed + torque_weight*torque, dict(action=action, velocity=speed, torque=torque)

    def predict(self, key, obs, history, motion, sensors, *, steps=10, use_joint=True, **_):
        prefix, cond, z = self.encode(history, use_joint=use_joint)
        a, hidden = self.expert.base.sample_actions(
            key, obs, num_steps=steps, condition=cond, extra_prefix=prefix, return_hidden=True)
        velocity, torque = self.respond(z, history, a, hidden)
        return dict(actions=a[..., :7], velocity=velocity, torque=torque)
