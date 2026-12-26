from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from route_a.fair91 import FairJoint
from route_a.kinchord import batch, split
from route_a.model import config
from route_a.pi05_baseline import Pi05Baseline


def test_joint32_flow_and_no_motion(monkeypatch):
    monkeypatch.setattr("route_a.joint89.REFERENCE", Path(__file__).with_name("synthetic_stats.json"))
    key = jax.random.key(8801)
    cfg = replace(config(True), max_token_len=200)
    obs = cfg.fake_obs()
    obs = replace(obs, tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:,50:].set(False))
    act = jax.random.normal(key,(1,20,32)).at[:,:,7:].set(0)
    h = jnp.zeros((1,34,92))
    b = batch((obs,act,(),jnp.ones((1,20,6)),jnp.arange(20)[None,:]<8))
    b = b._replace(history=h,targets=b.targets._replace(torque_ok=jnp.ones((1,20,6),bool)))
    model = FairJoint(key,None,True,None)
    graph,p,fixed = split(model,"full")
    assert "motion_in" not in p and "motion_out" not in p
    prefix,_,_ = model.encode(h)
    assert prefix[0].shape[1]==7 and prefix[1].all()
    # Disable joint inputs temporarily and compare against true baseline, including tail sampling.
    model.gate.value = jnp.array(0.)
    vanilla = Pi05Baseline(key,small=True)
    @jax.jit
    def probe(k):
        _,scores = model.loss(k,b,use_joint=False)
        x = model.predict(k,obs,h,jnp.full((1,4),jnp.nan),None,use_joint=False)
        y = vanilla.predict(k,obs,None,None,None)
        return scores["action"],vanilla.loss(k,b)[0],x,y
    a,ref,x,y = probe(jax.random.fold_in(key,31))
    np.testing.assert_allclose(a,ref,atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(x["actions"],y["actions"],atol=1e-5,rtol=1e-5)
    assert x["velocity"].shape==x["torque"].shape==(1,20,6)
    def objective(params):
        return nnx.merge(graph,params,fixed).loss(key,b)
    step = jax.jit(jax.value_and_grad(objective,has_aux=True))
    (loss,parts),grad = step(p)
    assert np.isfinite(loss)
    np.testing.assert_allclose(loss,parts["action"]+.1*parts["velocity"]+.03*parts["torque"],rtol=1e-5)
    w = grad["expert"]["base"]["action_out_proj"]["kernel"].value
    assert np.all(np.linalg.norm(w,axis=0)>0)
    assert np.linalg.norm(grad["residual"]["kernel"].value)>0
    # The dummy Gemma adaptive RMS gates start at zero. One SGD update opens
    # attention before checking the prefix gradient on this untrained backbone.
    updated = jax.tree.map(lambda x,g:x-1e-3*g,p,grad)
    _,grad2 = step(updated)
    assert np.linalg.norm(grad2["project"]["kernel"].value)>0


def test_current_frame_only():
    from route_a.six9 import Six
    from route_a.inputs import TOKEN_FILE
    import pytest
    if not TOKEN_FILE.is_file() or not Path("datasets/alicia_m_9b/manifest.json").exists():
        pytest.skip("Local pilot data unavailable")
    current,old = Six("val",visual_motion=False),Six("val")
    assert current.epoch(998)==old.epoch(998)
    for name in ("push_40_1","insert_40_2"):
        original=old.example(name,60)
        with patch("route_a.dataset9a.visual_delta",side_effect=AssertionError):
            new=current.example(name,60)
        assert len(new)==len(original)-1
        for left,right in zip(jax.tree.leaves(new),jax.tree.leaves(original[:-1]),strict=True):
            np.testing.assert_array_equal(left,right)
