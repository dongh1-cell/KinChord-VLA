from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from route_a.control90 import SevenControl
from route_a.intervene90 import MODES, intervene
from route_a.pi05_baseline import Pi05Baseline


def test_support_and_time_mask():
    calls = []
    def loss(*args, **kw):
        calls.append(kw.get("physical_dims"))
        return jnp.array([[1., 3., 900.]])
    def sample(*args, **kw):
        calls.append(kw.get("physical_dims"))
        return jnp.ones((1, 20, 32))
    model = SimpleNamespace(expert=SimpleNamespace(base=SimpleNamespace(
        compute_loss=loss, sample_actions=sample)))
    batch = SimpleNamespace(obs=None, actions=None, valid=jnp.array([[True, True, False]]))
    for cls in [SevenControl, Pi05Baseline]:
        assert cls.loss(model, None, batch)[0] == 2
        assert cls.predict(model, None, None, None, None, None)["actions"].shape == (1,20,7)
    assert calls == [7, 7, None, None]


def test_intervention_isolation():
    h, x = jnp.ones((1,34,92)), jnp.ones((1,4))
    def encode(history, motion, enabled):
        seen.update(h=history, x=motion, enabled=enabled)
        return "prefix", "direct", None
    def sample(*args, **kw):
        seen.update(kw)
        return jnp.ones((1,20,32))
    m = SimpleNamespace(encode=encode, expert=SimpleNamespace(base=SimpleNamespace(sample_actions=sample)))
    for mode in MODES[1:]:
        seen = {}
        intervene(m, mode, None, None, h, x, 10)
        assert seen["enabled"] == (mode not in ("no_prefix","no_physics"))
        assert (seen["condition"] is None) == (mode in ("no_direct","no_physics"))
        assert seen["physical_dims"] == 7 and seen["num_steps"] == 10
        np.testing.assert_array_equal(seen["x"], 0 if mode=="no_motion" else 1)
        np.testing.assert_array_equal(seen["h"][:,:,29:71], 0 if mode=="no_jacobian" else 1)
        np.testing.assert_array_equal(seen["h"][:,:,:29], 1)
        np.testing.assert_array_equal(seen["h"][:,:,71:], 1)


def test_small_control_gradient_and_sampling():
    import flax.nnx as nnx
    from route_a.kinchord import split
    from route_a.model import config
    from dataclasses import replace
    key = jax.random.key(8801)
    cfg = replace(config(True), max_token_len=200)
    b = SimpleNamespace(obs=cfg.fake_obs(), actions=cfg.fake_act(),
                        valid=jnp.ones((1,20),bool))
    g, p, fixed = split(SevenControl(key, small=True), "full")
    def fn(params):
        net = nnx.merge(g, params, fixed)
        return net.loss(key,b)[0]
    loss, grad = jax.jit(jax.value_and_grad(fn))(p)
    assert np.isfinite(loss)
    dw = grad["expert"]["base"]["action_out_proj"]["kernel"].value
    assert np.linalg.norm(dw[:, :7]) > 0
    np.testing.assert_array_equal(dw[:, 7:], 0)
    def sample(params):
        return nnx.merge(g,params,fixed).predict(key,b.obs,None,None,None,steps=2)["actions"]
    a = jax.jit(sample)(p)
    assert a.shape==(1,20,7) and np.isfinite(a).all()
