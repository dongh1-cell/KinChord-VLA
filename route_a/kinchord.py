"""KinChord v0.2: independently visible proprioception and sampled response readout."""
from dataclasses import replace
from typing import NamedTuple

import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import gemma

from .checkpoint import materialize
from .model import RouteA, config
from .prefix import PrefixPolicy


class Sensors(NamedTuple):
    torque: jax.Array            # B,8,6, calibrated N m
    torque_ok: jax.Array
    dynamics: jax.Array          # B,8,6,6,2: inertia and its acceleration contribution
    dynamics_ok: jax.Array


class Targets(NamedTuple):
    velocity: jax.Array          # B,20,6 in rad/s
    velocity_ok: jax.Array
    torque: jax.Array            # B,20,6 in N m, optional
    torque_ok: jax.Array


class Batch(NamedTuple):
    obs: object
    actions: jax.Array
    history: tuple
    valid: jax.Array
    motion: jax.Array
    sensors: Sensors
    targets: Targets


def batch(example):
    """Existing six-task and Alicia-D adapters. Missing sensors have no supervision."""
    obs, a, h, y, valid, *rest = example
    if len(rest)>1 or a.shape[1:]!=(20,32) or y.shape[1:]!=(20,6):
        raise ValueError("Expected a six-axis 20-step example")
    if np.asarray(obs.tokenized_prompt_mask)[:,-7:].any():
        raise ValueError("Reserve seven unused prompt positions")
    b = len(a)
    zero = np.zeros((b,8,6),np.float32)
    dyn = np.zeros((b,8,6,6,2),np.float32)
    sensors = Sensors(zero,zero.astype(bool),dyn,dyn.astype(bool))
    target = Targets(y,np.broadcast_to(np.asarray(valid)[...,None],y.shape),
                     np.zeros(y.shape,np.float32),np.zeros(y.shape,bool))
    return Batch(obs,a,h,valid,rest[0] if rest else np.zeros((b,4),np.float32),sensors,target)


def features(x, valid):
    good = valid & jnp.isfinite(x)
    return jnp.concatenate((jnp.where(good,x,0.),good.astype(jnp.float32)),axis=-1)


def regression(pred, target, valid, time):
    good = valid & jnp.isfinite(target)
    err = jnp.where(good,pred-jnp.where(good,target,0.),0.)
    return (optax.huber_loss(err)*(1-time[:,None,None])**2).sum()/jnp.maximum(1,good.sum())


class KinChord(PrefixPolicy):
    def __init__(self, expert, cfg, key):
        k1,k2 = jax.random.split(key)
        width = gemma.get_config(cfg.paligemma_variant).width
        super().__init__(expert,k1,width)
        # PrefixPolicy copies the direct encoder values. Joint training donates
        # both sets of buffers, so each branch needs its own storage.
        nnx.update(self.encoder,jax.tree.map(jnp.copy,nnx.state(self.encoder,nnx.Param)))
        rngs = nnx.Rngs(k2)
        self.motion_in = nnx.Linear(4,128,rngs=rngs)
        self.motion_out = nnx.Linear(128,width,rngs=rngs)
        self.load_node = nnx.Linear(2,64,use_bias=False,rngs=rngs)
        self.load_edge = nnx.Linear(4,64,use_bias=False,rngs=rngs)
        self.load_time = nnx.Linear(8*64,64,use_bias=False,rngs=rngs)
        self.torque_head = nnx.Linear(gemma.get_config(cfg.action_expert_variant).width,6,rngs=rngs)

    def inputs(self, h, x, sensor, use_joint=True, use_direct=True):
        # No simulator object IDs. Same causal residual is available to both branches.
        mask = h[-1][:,:,None]
        node = features(sensor.torque[...,None],(sensor.torque_ok & mask)[...,None])
        edge = features(sensor.dynamics,sensor.dynamics_ok & mask[...,None,None])
        load = self.load_node(node)+self.load_edge(edge).mean(axis=3)
        load = self.load_time(jnp.tanh(load).transpose(0,2,1,3).reshape(len(x),6,-1))
        joints = self.project(jax.nn.gelu(self.hidden(self.norm(self.encoder.encode(h)+load))))
        motion = self.motion_out(jnp.tanh(self.motion_in(x)))[:,None]
        valid = jnp.broadcast_to(h[-1].any(axis=1,keepdims=True),joints.shape[:2]) & use_joint
        prefix = (jnp.concatenate([motion,joints],axis=1),
                  jnp.concatenate([x[:,2:3]>0,valid],axis=1),"reserved")
        direct = self.expert.physics.encode(h)+load
        def condition(tokens):
            mixed = self.expert.physics.inject(tokens,direct)
            return jnp.where(h[-1].any(axis=1)[:,None,None],mixed,tokens)
        return prefix,condition if use_direct else None

    def responses(self,hidden):
        hidden = hidden.astype(jnp.float32)
        return self.expert.response(hidden),self.torque_head(hidden)

    def loss(self,key,b,*,use_joint=True,use_direct=True,velocity_weight=.1,torque_weight=0.):
        prefix,cond = self.inputs(b.history,b.motion,b.sensors,use_joint,use_direct)
        fm,h,t = self.expert.base.compute_loss(key,b.obs,b.actions,condition=cond,extra_prefix=prefix,
                                               physical_dims=7,return_hidden=True,train=False)
        vel,tau = self.responses(h)
        y = b.targets
        act = jnp.where(b.valid,fm,0.).sum()/jnp.maximum(1,b.valid.sum())
        v = regression(vel,y.velocity,y.velocity_ok & b.valid[...,None],t)
        torque = regression(tau,y.torque,y.torque_ok & b.valid[...,None],t)
        return act+velocity_weight*v+torque_weight*torque,dict(action=act,velocity=v,torque=torque)

    def predict(self,key,obs,history,motion,sensors,*,steps=10,use_joint=True,use_direct=True,
                calibrated_torque=False):
        prefix,cond = self.inputs(history,motion,sensors,use_joint,use_direct)
        a,h = self.expert.base.sample_actions(key,obs,num_steps=steps,condition=cond,
                            extra_prefix=prefix,physical_dims=7,return_hidden=True)
        v,tau = self.responses(h)
        return dict(actions=a[...,:7],velocity=v,torque=tau if calibrated_torque else None)


def create(key,scope,params=None,small=False):
    if scope not in ("joint","full"):
        raise ValueError(scope)
    cfg = replace(config(small),max_token_len=200)
    if not small:
        cfg = replace(cfg,action_expert_variant="gemma_300m",
                      paligemma_variant="gemma_2b_lora" if scope=="joint" else "gemma_2b")
    k1,k2,k3 = jax.random.split(key,3)
    base = cfg.create(k1) if params is None else materialize(cfg.create,k1,params)
    model = KinChord(RouteA(base,cfg,"D",k2),cfg,k3)
    model.eval()
    return model


def select(path,_):
    if path[:3]!=("expert","base","PaliGemma"):
        return True
    if path[3]!="llm":
        return False
    return any(str(x).endswith("_1") for x in path[4:]) or "lora" in str(path[-1])


def split(model,scope):
    if scope not in ("joint","full"):
        raise ValueError(scope)
    return nnx.split(model,nnx.Param if scope=="full" else nnx.All(nnx.Param,select),...)


def counts(scope):
    model = nnx.eval_shape(lambda k:create(k,scope),jax.random.key(0))
    _,p,_ = split(model,scope)
    groups = {}
    for path,x in flatten_dict(p.to_pure_dict()).items():
        if x is None:
            continue
        g = "physics"
        if path[:2]==("expert","base"):
            g = "expert"
            if path[2]=="PaliGemma":
                if path[3]=="img":
                    g = "vision"
                elif not any(str(k).endswith("_1") for k in path[4:]):
                    g = "vlm"
        groups[g] = groups.get(g,0)+x.size
    return dict(groups=groups,trainable=sum(groups.values()),
                total=sum(x.size for x in jax.tree.leaves(nnx.state(model,nnx.Param))))


if __name__=="__main__":
    for scope in ("joint","full"):
        print(scope,counts(scope))
