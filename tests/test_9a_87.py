from dataclasses import replace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.gemma import get_config
from route_a.build9a import split
from route_a.dataset9a import schedule
from route_a.fusion87 import loss, residual, sample
from route_a.model import RouteA, config
from route_a.motion85 import init_projection
from route_a.prefix import PrefixPolicy, attention_params, prefix_params
from route_a.tasks9 import TASKS, scenario


def test_group_split():
    rows = {f"{t}_{g}_{b}":dict(task=t,group=g,split=split(g),accepted=True)
            for t in TASKS for g in range(50) for b in range(4)}
    used = set()
    for part, n in zip(("train","val","test"),(3360,420,420)):
        keys = schedule(rows,part,0)
        assert len(set(keys)) == len(keys) == n
        assert keys == schedule(rows,part,0)
        groups = {rows[k]["group"] for k,_ in keys}
        assert groups.isdisjoint(used)
        used.update(groups)
        for i in range(0,len(keys),3):
            assert {rows[k]["task"] for k,_ in keys[i:i+3]}==set(TASKS)
    assert len(used)==50
    for t in TASKS:
        paths = [scenario(t,1,b) for b in range(4)]
        if t=="push":
            assert paths[0]["prompt"]==paths[2]["prompt"]
            assert paths[0]["mass"]!=paths[2]["mass"]
        else:
            assert len({s["prompt"] for s in paths})==4


def test_gate_masks():
    m = jnp.ones((2,1,8))
    j = jnp.ones((2,6,8))
    valid = jnp.array([[False]*6,[True]*6])
    for method in ("mean","attention"):
        def delta(g):
            return residual(m,j,valid,g,method)
        assert (delta(jnp.zeros(8))==0).all()
        assert (delta(jnp.ones(8))[0]==0).all()
        assert (jax.grad(lambda g:delta(g).sum())(jnp.zeros(8))>0).all()


def test_small_policy_m1_equivalence():
    cfg = config(small=True)
    key = jax.random.key(42)
    width = get_config(cfg.paligemma_variant).width
    from flax.traverse_util import flatten_dict, unflatten_dict
    expert = RouteA(cfg.create(key),cfg,"D",key)
    # The dummy backbone initializes its attention output gate to zero.
    state = nnx.state(expert.base)
    leaves = flatten_dict(state.to_pure_dict())
    for path, value in leaves.items():
        if "pre_attention_norm_1" in path and path[-1] == "bias":
            leaves[path] = value.at[..., -value.shape[-1]//3:].set(1.)
    state.replace_by_pure_dict(unflatten_dict(leaves))
    nnx.update(expert.base,state)
    model = PrefixPolicy(expert,key,width)
    model.eval()
    graph,att,joint,fixed = nnx.split(model,nnx.All(nnx.Param,attention_params),
                                     nnx.All(nnx.Param,prefix_params),...)
    p = dict(att=att,joint=joint,motion=init_projection(2,width),gate=jnp.zeros(width))
    obs = cfg.fake_obs()
    obs = replace(obs,tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:,-7:].set(False))
    h = tuple(jnp.ones(s) for s in [(1,8,6,6),(1,8,6,6,4),(1,8,2)])+(jnp.ones((1,8),bool),)
    x = jnp.ones((1,4))
    batch = (obs,cfg.fake_act(),h,jnp.ones((1,20,6)),jnp.ones((1,20),bool),x)
    base = loss(graph,p,fixed,key,batch,"M1")[0]
    np.testing.assert_allclose(loss(graph,p,fixed,key,batch)[0],base,atol=1e-6)
    args = (graph,p,fixed,key,obs,h,x)
    ref = sample(*args,method="M1")
    np.testing.assert_allclose(sample(*args),ref,atol=1e-6)
    p["gate"] = jnp.full((width,),.3)
    changed = sample(*args)
    assert jnp.isfinite(changed).all() and not jnp.allclose(ref,changed)
