"""Auxiliary J2/J3 difference loss. Pair order is [-, +], axes are [J2, J3]."""
import jax
import jax.numpy as jnp
import numpy as np


def change(response):
    """[history, driver, sign, step, 12] -> [history, driver, first 5, 2].

    The 12 response channels are six angular velocities then six torques.
    Return the J3 response to J2 intervention and the J2 response to J3.
    """
    if (response.ndim != 5 or response.shape[1:3] != (2, 2)
            or response.shape[3] < 5 or response.shape[4] != 12):
        raise ValueError("Expected grouped J2/J3 interventions")
    delta = response[:, :, 1, :5] - response[:, :, 0, :5]
    return jnp.stack((delta[:, 0][..., [2, 8]], delta[:, 1][..., [1, 7]]), axis=1)


def train_scales(train):
    """Compute physically meaningful normalizers on the training split only."""
    if set(train['g']) != set(range(40)):
        raise ValueError("Expected exactly layouts 0 through 39")
    scale = np.mean(np.abs(np.asarray(change(jnp.asarray(train['y'][..., 6:18])))),
                    axis=(0, 2), dtype=np.float64)
    if not np.isfinite(scale).all() or np.min(scale) < 1e-6:
        raise ValueError("Degenerate paired response")
    return scale.astype('f')


def delta_loss(pred, target, scale):
    """Equal-weight, dimensionless Huber over directions, physical channels and time."""
    if pred.shape != target.shape or scale.shape != (2, 2):
        raise ValueError("Expected paired targets and two scales per intervention axis")
    diff = change(pred) - jax.lax.stop_gradient(change(target))
    err = diff / jax.lax.stop_gradient(scale[None, :, None, :])
    absolute = jnp.abs(err)
    return jnp.mean(jnp.where(absolute < 1, .5 * err**2, absolute - .5))
