"""Matched action support, with the same parameters and inputs as the vanilla policy."""
import jax.numpy as jnp

from .pi05_baseline import Pi05Baseline


class SevenControl(Pi05Baseline):
    def loss(self, key, b, **_):
        fm = self.expert.base.compute_loss(key, b.obs, b.actions, train=False, physical_dims=7)
        action = jnp.where(b.valid, fm, 0.).sum() / b.valid.sum()
        return action, dict(action=action)

    def predict(self, key, obs, history, motion, sensors, *, steps=10, **_):
        a = self.expert.base.sample_actions(key, obs, num_steps=steps, physical_dims=7)
        return dict(actions=a[..., :7])
