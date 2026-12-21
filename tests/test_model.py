import jax
import jax.numpy as jnp
import numpy as np
import pytest
import flax.nnx as nnx
from route_a.checkpoint import checked_weights, init
from route_a.model import RouteA, config


def test_flow():
    cfg = config(small=True)
    key = jax.random.key(42)
    base = cfg.create(key)
    restored = init(jax.random.key(23), "D", nnx.state(base).to_pure_dict(), small=True)
    np.testing.assert_array_equal(restored.base.action_out_proj.kernel.value, base.action_out_proj.kernel.value)
    obs, actions = cfg.fake_obs(), cfg.fake_act()
    hist = tuple(jnp.ones(s) for s in [(1,8,6,6),(1,8,6,6,4),(1,8,2)]) + (jnp.ones((1,8),bool),)
    velocity = jnp.ones((1,20,6))
    mask = jnp.ones((1,20), bool)
    model = RouteA(base, cfg, "D", key)
    original = base.compute_loss(key, obs, actions).mean()
    score, y = model.loss(key, obs, actions, hist, velocity, mask, weight=0, train=False)
    assert y.shape == velocity.shape
    np.testing.assert_allclose(score, original, rtol=1e-6)
    expected = base.sample_actions(key, obs, num_steps=2)
    np.testing.assert_allclose(model.sample(key, obs, hist, num_steps=2), expected, atol=1e-5)
    model.physics.gate.value = jnp.array(0.2)
    changed = model.sample(key, obs, hist, num_steps=2)
    assert jnp.isfinite(changed).all() and not jnp.allclose(expected, changed)
    for variant in "ABCD":
        obj = RouteA(base, cfg, variant, key)
        value, pred = obj.loss(key, obs, actions, hist, velocity, mask, train=False)
        assert jnp.isfinite(value) and (pred is None) == (variant in "AB")


def test_weights():
    template = dict(w=np.zeros(2), lora_a=np.zeros(3))
    partial = checked_weights(template, dict(w=np.ones(2)))
    assert list(partial) == ["w"]
    with pytest.raises(ValueError):
        checked_weights(template, {})
    with pytest.raises(ValueError):
        checked_weights(template, dict(w=np.zeros(3)))


def test_joint_prefix_mask_and_cache():
    from dataclasses import replace
    from route_a.prefix import PrefixPolicy
    from openpi.models.gemma import get_config

    cfg = config(small=True)
    key = jax.random.key(61)
    expert = init(key, "D", small=True)
    # Dummy adaRMS gates start closed. Open the action attention residual
    # so a changed KV prefix can affect an untrained test model.
    from flax.traverse_util import flatten_dict, unflatten_dict
    state = nnx.state(expert.base)
    leaves = flatten_dict(state.to_pure_dict())
    for path, x in leaves.items():
        if "pre_attention_norm_1" in path and path[-1] == "bias":
            leaves[path] = x.at[..., -x.shape[-1]//3:].set(1.)
    state.replace_by_pure_dict(unflatten_dict(leaves))
    nnx.update(expert.base, state)
    model = PrefixPolicy(expert, key, get_config(cfg.paligemma_variant).width)
    obs = cfg.fake_obs()
    obs = replace(obs, tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:, -6:].set(False))
    hist = tuple(jnp.ones(s) for s in [(1,8,6,6),(1,8,6,6,4),(1,8,2)]) + (jnp.ones((1,8),bool),)
    assert model.encoder.node is not model.expert.physics.node
    np.testing.assert_array_equal(model.encoder.encode(hist), expert.physics.encode(hist))
    tokens, valid = model.tokens(hist)
    assert valid.all() and tokens.shape[1] == 6
    assert not model.tokens(hist[:-1]+(jnp.zeros((1,8),bool),))[1].any()
    baseline = expert.sample(key, obs, hist, num_steps=2)
    masked = model.sample(key, obs, hist, "masked", steps=2)
    np.testing.assert_allclose(masked, baseline, atol=1e-5)
    enabled = model.sample(key, obs, hist, "V4", steps=2)
    assert jnp.isfinite(enabled).all() and not jnp.allclose(enabled, baseline)
