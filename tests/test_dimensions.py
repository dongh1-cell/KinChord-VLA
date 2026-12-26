"""Check that the control uses the joint policy's *same* flow when additions are off."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from route_a.control90 import SevenControl
from route_a.intervene90 import intervene
from route_a.joint89 import create_joint
from route_a.model import config
from route_a.pi05_baseline import Pi05Baseline


def test_common_flow_without_extra_information(monkeypatch):
    monkeypatch.setattr("route_a.joint89.REFERENCE", Path(__file__).with_name("synthetic_stats.json"))
    key = jax.random.key(8801)
    cfg = replace(config(True), max_token_len=200)
    obs = cfg.fake_obs()
    obs = replace(obs, tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:, :50].set(True)
                  .at[:, 50:].set(False))
    a = jax.random.normal(key, (1,20,32)).at[:,:,7:].set(0)
    b = SimpleNamespace(obs=obs,actions=a,valid=jnp.arange(20)[None,:]<8)
    vanilla = Pi05Baseline(key,small=True)
    seven = SevenControl(key,small=True)
    joint = create_joint(key, "full", None, True, None)
    history = jnp.zeros((1,34,92))
    motion = jnp.zeros((1,4))
    prefix,_,_ = joint.encode(history,motion,False)
    assert not np.any(prefix[1])
    @jax.jit
    def losses(k):
        l32 = vanilla.loss(k,b)[0]
        l7 = seven.loss(k,b)[0]
        base = joint.expert.base
        f32 = base.compute_loss(k,obs,a,extra_prefix=prefix)
        f7 = base.compute_loss(k,obs,a,extra_prefix=prefix,physical_dims=7)
        return l32,l7,f32[0,:8].mean(),f7[0,:8].mean()
    l32,l7,j32,j7 = losses(jax.random.fold_in(key,31))
    np.testing.assert_allclose([l32,l7],[j32,j7],rtol=1e-5,atol=1e-6)
    @jax.jit
    def draw(k):
        expected=seven.predict(k,obs,history,motion,None,steps=10)["actions"]
        actual=intervene(joint,"no_physics",k,obs,history,motion,10)["actions"]
        x=joint.expert.base.sample_actions(k,obs,num_steps=10,physical_dims=7)
        return expected,actual,x[...,7:]
    expected,actual,pad = draw(jax.random.fold_in(key,38))
    np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(pad,0,atol=2e-6)
