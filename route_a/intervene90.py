"""Frozen-policy interventions. Keep the observation, rollout noise and targets unchanged."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .joint89 import history


MODES = ("intact", "no_prefix", "no_direct", "no_physics", "no_motion",
         "no_jacobian", "swap_history")


def donor(ds, cfg, task, group, branch, at):
    """Derange validation groups at fixed task, branch and time. Never use future labels."""
    if not 40 <= group < 45 or ds.partition != "val":
        raise ValueError("History swaps are validation-only")
    name = f"{task}_{40 + (group - 39) % 5}_{branch}"
    episode = (ds.air if name in ds.air.rows else ds.contact).episode(name)
    path = Path(cfg["loads"]) / (name + ".npz")
    with np.load(path, allow_pickle=False) as a:
        if str(a["parent"]) != ds.rows[name]["sha256"]:
            raise ValueError("Donor history mismatch")
        return history(episode, at, a["interval_nm"], a["dynamics"][..., 0])


def intervene(model, mode, key, obs, h, motion, steps):
    if mode not in MODES or mode == "intact":
        raise ValueError(mode)
    if mode == "no_jacobian":
        # Zero only the two Gram matrices. prepare() builds their dynamic terms from these.
        h = h.at[:, :, 29:71].set(0)
    if mode == "no_motion":
        motion = jnp.zeros_like(motion)
    prefix, cond, _ = model.encode(h, motion, mode not in ("no_prefix", "no_physics"))
    if mode in ("no_direct", "no_physics"):
        cond = None
    actions = model.expert.base.sample_actions(
        key, obs, num_steps=steps, condition=cond, extra_prefix=prefix, physical_dims=7)
    # No response predictions are scored on deliberately corrupted observations.
    return dict(actions=actions[..., :7])
