"""M1-compatible joint residual in the existing motion slot."""
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from .motion85 import init_projection, prefix
from .motion_data import digest
from .motion_protocol import SOURCE
from .prefix import attention_params, prefix_params, restore, setup

M1 = {
    8501: "7b61947bad921a7867cf31261db52537e27c84d202d060257ef500c11617b917",
    8502: "b96e35b8514841bb67bc5c89e2a5173692ff2168de1a49d9be052f4bc9d8294b",
    8503: "46e68d28e3a6353e9c63d6cfd9bb32be3b317b3017781dcedd91eca32a3aba91",
}


def initialize(seed, root=Path("outputs/fusion86")):
    """Full-backbone entry point for the isolated training workspace."""
    folder = root/f"M1_{seed}"
    if digest(folder/"weights.npz") != M1[seed]:
        raise ValueError("Wrong M1 checkpoint")
    graph, initial, fixed = setup(SOURCE,"V1")
    policy = nnx.merge(graph,initial,fixed)
    policy.eval()
    graph, att, joint, fixed = nnx.split(policy,nnx.All(nnx.Param,attention_params),
                                         nnx.All(nnx.Param,prefix_params),...)
    template = dict(att=att,joint=joint,motion=init_projection(seed,2048))
    p = restore(folder,template)
    p["gate"] = jnp.zeros(2048)
    return graph, p, fixed


def unit_rms(x):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x),axis=-1,keepdims=True)+1e-6)


def residual(motion, joints, valid, gate, method):
    """Pool only observed joints. Zero gate preserves both embeddings and masks."""
    if method not in ("mean","attention"):
        raise ValueError(method)
    k = unit_rms(joints)
    logits = (k*unit_rms(motion)).mean(-1)*4 if method=="attention" else jnp.zeros_like(valid,dtype=k.dtype)
    weights = jax.nn.softmax(jnp.where(valid,logits,-1e9),axis=1)
    summary = jnp.sum(jnp.where(valid[...,None],k,0.)*weights[...,None],axis=1,keepdims=True)
    scale = jnp.sqrt(jnp.mean(motion**2,axis=-1,keepdims=True)+1e-6)
    return .25*scale*jnp.tanh(gate)*unit_rms(summary)


def extra(policy, p, history, x, method="attention"):
    tokens, mask, placement = prefix(p["motion"],x)
    if method=="M1":
        return tokens,mask,placement
    joints,valid = policy.tokens(history)
    change = residual(tokens[:,:1],joints,valid,p["gate"],method)
    tokens = tokens.at[:,:1].add(jnp.where(mask[:,:1,None],change,0.))
    return tokens,mask,placement


def loss(graph, p, fixed, key, batch, method="attention"):
    obs, actions, history, velocity, valid, x = batch
    policy = nnx.merge(graph,p["att"],p["joint"],fixed)
    return policy.expert.loss(key,obs,actions,history,velocity,valid,metrics=True,
                              train=False,extra_prefix=extra(policy,p,history,x,method))


def sample(graph, p, fixed, key, obs, history, x, method="attention"):
    policy = nnx.merge(graph,p["att"],p["joint"],fixed)
    return policy.expert.sample(key,obs,history,extra_prefix=extra(policy,p,history,x,method))
