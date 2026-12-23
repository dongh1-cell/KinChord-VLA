import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import replace

from route_a.kinchord import create, batch, split, regression, counts
from route_a.model import config
from route_a.loads88 import attach


def test_scopes():
    j,f = counts("joint"),counts("full")
    assert "vision" not in j["groups"]
    assert j["groups"]["expert"]==f["groups"]["expert"]>400_000_000
    assert f["total"]==f["trainable"]>3_000_000_000


def test_masked_torque():
    target = jnp.array([[[jnp.nan,2.]]])
    good = jnp.ones_like(target,dtype=bool)
    def loss(p):
        return regression(p,target,good,jnp.zeros(1))
    grad = jax.grad(loss)(jnp.zeros_like(target))
    np.testing.assert_array_equal(grad,[[[0,-1]]])


def test_load_alignment(tmp_path):
    cfg = config(True)
    obs = cfg.fake_obs()
    obs = replace(obs,tokenized_prompt_mask=jnp.zeros_like(obs.tokenized_prompt_mask))
    b = batch((obs,cfg.fake_act(),(),jnp.zeros((1,20,6)),np.arange(20)[None]<8))
    path = tmp_path/"sample.npz"
    tau = np.broadcast_to(np.arange(90,dtype="f")[:,None],(90,6))
    dyn = np.broadcast_to(tau[:,0,None,None,None],(90,6,6,2))
    np.savez(path,interval_nm=tau,dynamics=dyn,parent="example")
    out = attach(b,path,82,"example")
    assert out.sensors.torque[0,-1,0]==81
    assert out.sensors.dynamics[0,-1,0,0,0]==82
    np.testing.assert_array_equal(out.targets.torque[0,:8,0],np.arange(82,90))
    assert out.targets.torque_ok.sum()==8*6


def test_kinchord():
    key = jax.random.key(4)
    model = create(key,"joint",small=True)
    cfg = replace(config(True),max_token_len=200)
    obs = cfg.fake_obs()
    obs = replace(obs,tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:,-7:].set(False))
    h = tuple(jnp.ones(s) for s in [(1,8,6,6),(1,8,6,6,4),(1,8,2)])+(jnp.ones((1,8),bool),)
    b = batch((obs,cfg.fake_act(),h,jnp.ones((1,20,6)),jnp.ones((1,20),bool)))
    p,_ = model.inputs(h,b.motion,b.sensors)
    np.testing.assert_array_equal(p[1],[[False]+[True]*6])
    missing = b.sensors._replace(torque=np.full_like(b.sensors.torque,np.nan))
    np.testing.assert_array_equal(p[0],model.inputs(h,b.motion,missing)[0][0])
    valid = b.sensors._replace(torque_ok=np.ones_like(b.sensors.torque_ok),
                               torque=np.ones_like(b.sensors.torque))
    assert not np.allclose(p[0],model.inputs(h,b.motion,valid)[0][0])
    graph,trainable,fixed = split(model,"joint")
    def objective(t):
        return nnx.merge(graph,t,fixed).loss(key,b)
    (value,metrics),g = jax.jit(jax.value_and_grad(objective,has_aux=True))(trainable)
    assert np.isfinite(value) and metrics["torque"]==0.
    assert np.linalg.norm(g['expert']['response']['kernel'].value)>0
    result = jax.jit(lambda: model.predict(key,obs,h,b.motion,b.sensors,steps=2))()
    assert result['actions'].shape==(1,20,7)
    assert result['velocity'].shape==(1,20,6) and result['torque'] is None
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(result))
