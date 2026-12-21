"""A/B/C/D experiments share one pi05 backbone and the same action format."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import gemma, pi0_config


def config(small=False):
    return pi0_config.Pi0Config(
        pi05=True, action_horizon=20, action_dim=32,
        paligemma_variant="dummy" if small else "gemma_2b_lora",
        action_expert_variant="dummy" if small else "gemma_300m_lora",
        dtype="float32" if small else "bfloat16",
        max_token_len=8 if small else 200,
    )


class JointFeatures(nnx.Module):
    """One token per joint; edge-conditioned messaging precedes temporal pooling."""
    def __init__(self, rngs, d=64):
        self.node = nnx.Linear(6 + 6 + 2, d, rngs=rngs)
        self.edge = nnx.Linear(4, d, rngs=rngs)
        self.temporal = nnx.Linear(8*d, d, rngs=rngs)

    def encode(self, history):
        x, edges, grip, valid = history
        ids = jnp.broadcast_to(jnp.eye(6), x.shape)
        g = jnp.broadcast_to(grip[:, :, None, :], x.shape[:-1] + (2,))
        h = jnp.tanh(self.node(jnp.concatenate([x, ids, g], axis=-1)))
        message = jnp.einsum("btijd,btjd->btid", jnp.tanh(self.edge(edges)), h) / 6
        h = jnp.where(valid[..., None, None], h + message, 0.)
        return self.temporal(h.transpose(0, 2, 1, 3).reshape(h.shape[0], 6, -1))


class JointEncoder(JointFeatures):
    def __init__(self, width, rngs, d=64):
        super().__init__(rngs, d)
        self.query = nnx.Linear(width, d, rngs=rngs)
        self.output = nnx.Linear(d, width, use_bias=False, rngs=rngs)
        self.gate = nnx.Param(jnp.zeros(()))

    def inject(self, tokens, z):
        logits = self.query(tokens) @ z.swapaxes(-1, -2) / z.shape[-1]**0.5
        update = self.output(jax.nn.softmax(logits, axis=-1) @ z)
        return tokens + (self.gate.value * update).astype(tokens.dtype)


class RouteA(nnx.Module):
    def __init__(self, backbone, cfg, variant, key):
        if not cfg.pi05 or variant not in {"A", "B", "C", "D"}:
            raise ValueError("Use pi05 with one of A, B, C, D")
        self.base = backbone
        width = gemma.get_config(cfg.action_expert_variant).width
        rngs = nnx.Rngs(key)
        self.physics = JointEncoder(width, rngs) if variant in ("B", "D") else None
        self.response = nnx.Linear(width, 6, rngs=nnx.Rngs(jax.random.fold_in(key, 1))) if variant in ("C", "D") else None

    def condition(self, history):
        if self.physics is None:
            return None
        z = self.physics.encode(history)
        return lambda tokens: self.physics.inject(tokens, z)

    def loss(self, key, obs, actions, history, velocity, mask, weight=0.1, train=True,
             metrics=False, extra_prefix=None, direct=True):
        kwargs = {} if extra_prefix is None else {"extra_prefix": extra_prefix}
        fm, hidden, time = self.base.compute_loss(
            key, obs, actions, train=train, return_hidden=True,
            condition=self.condition(history) if direct else None, **kwargs)
        denom = jnp.maximum(1, mask.sum())
        action_loss = jnp.where(mask, fm, 0.).sum() / denom
        if self.response is None:
            if metrics:
                return action_loss, {"flow": action_loss}
            return action_loss, None
        predicted = self.response(hidden.astype(jnp.float32))
        err = predicted - jnp.where(mask[..., None], velocity, 0.)
        huber = jnp.where(jnp.abs(err) < 1, 0.5*err**2, jnp.abs(err)-0.5).mean(-1)
        aux = (jnp.where(mask, huber, 0.) * (1-time[:, None])**2).sum() / denom
        total = action_loss + weight*aux
        if metrics:
            mae = jnp.where(mask[..., None], jnp.abs(err), 0.).sum() / (6 * denom)
            return total, {"flow": action_loss, "response_loss": aux, "velocity_mae": mae}
        return total, predicted

    def sample(self, key, obs, history, *, direct=True, **kwargs):
        return self.base.sample_actions(key, obs, condition=self.condition(history) if direct else None, **kwargs)
