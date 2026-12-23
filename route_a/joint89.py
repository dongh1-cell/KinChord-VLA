"""Joint KinChord Base + pi05. Reuse the exact physics feature contract."""
from dataclasses import replace
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as j
import numpy as np
from openpi.models import gemma
from .checkpoint import materialize
from .model import RouteA,config
from .kinchord import regression
from .dynamics import Dynamics,KinChordEncoder,ResponseDecoder,prepare,tri
from .dyn_eval import restore
from .build9a import REFERENCE
from .motion_data import digest


def history(data,t,tau,mass):
    # 34 readings ending at t. Commands and torque are intervals ending at or before t.
    if t<1 or t>=len(data['state']) or len(tau)<t or len(mass)<=t:
        raise ValueError('Misaligned history')
    i = np.arange(t-33,t+1)
    k = np.maximum(i,0)
    rows = np.zeros((34,92),np.float32)
    rows[:,:6] = data['state'][k,:6]
    rows[:,21] = data['state'][k,6]/1000
    rows[:-1,6:12] = data['sent'][k[:-1],:6]
    rows[:-1,12:18] = tau[k[:-1]]
    rows[i<0,6:12] = data['state'][0,:6]
    rows[i<0,12:18] = 0
    for col,m in [(29,data['edges'][...,0]),(50,data['edges'][...,1]),(71,mass)]:
        rows[:,col:col+21] = m[k[:,None],tri[0],tri[1]]
    if not np.isfinite(rows).all():
        raise ValueError('nonfinite physical history')
    return rows[None]


def attach_history(b,ds,name,t,path):
    branch = ds.air if name in ds.air.rows else ds.contact
    data = branch.episode(name)
    with np.load(path,allow_pickle=False) as f:
        x = history(data,t,f['interval_nm'],f['dynamics'][...,0])
    if np.asarray(b.obs.tokenized_prompt_mask)[:,-8:].any():
        raise ValueError('Need eight free prefix slots')
    return b._replace(history=x)


def physical_params(path,small):
    if small:
        x = prepare(j.zeros((1,54,92)),j.zeros((1,32,6),bool),j.ones(1,bool))
        p = Dynamics(32,1,4).init(jax.random.key(1),x)['params']
    else:
        path = Path(path)
        cfg = json.loads((path.parent/'config.json').read_bytes())
        if cfg['smoke'] or cfg['source']['dynamics']!=digest(Path(__file__).with_name('dynamics.py')):
            raise ValueError('Physics contract changed')
        p = restore(path)
        for name,n in [('encoder',26299297),('decoder',16845334)]:
            if sum(v.size for v in jax.tree.leaves(p[name]))!=n:
                raise ValueError(name)
    return {name:p[name] for name in ('encoder','decoder')}


class Joint(nnx.Module):
    def __init__(self,base,cfg,key,params,small):
        self.expert = RouteA(base,cfg,'A',key)
        self.dims = (32,1,4) if small else (512,4,8)
        self.physics = jax.tree.map(lambda a:nnx.Param(j.asarray(a)),params)
        vlm = gemma.get_config(cfg.paligemma_variant).width
        expert = gemma.get_config(cfg.action_expert_variant).width
        d = self.dims[0]
        rngs = nnx.Rngs(key)
        self.project = nnx.Linear(d,vlm,rngs=rngs)
        self.motion_in = nnx.Linear(4,128,rngs=rngs)
        self.motion_out = nnx.Linear(128,vlm,rngs=rngs)
        self.query = nnx.Linear(expert,d,rngs=rngs)
        self.inject = nnx.Linear(d,expert,use_bias=False,rngs=rngs)
        self.gate = nnx.Param(j.array(.01))
        self.residual = nnx.Linear(expert,12,kernel_init=jax.nn.initializers.zeros,rngs=rngs)
        stats = json.loads(REFERENCE.read_bytes())['stats']['actions']
        self.lo = tuple(stats['q01'][:6])
        self.hi = tuple(stats['q99'][:6])

    def weights(self,name):
        return {'params':jax.tree.map(lambda p:p.value,self.physics[name],is_leaf=lambda a:isinstance(a,nnx.Param))}

    def encode(self,h,motion,use_joint):
        b = len(h)
        x = prepare(j.pad(h,((0,0),(0,20),(0,0))),j.zeros((b,32,6),bool),j.ones(b,bool))
        z,_ = KinChordEncoder(*self.dims).apply(self.weights('encoder'),x.nodes,x.edges)
        z = z.astype(j.float32)
        m = self.motion_out(j.tanh(self.motion_in(motion)))[:,None]
        valid = j.concatenate([motion[:,2:3]>0,j.full((b,7),use_joint)],1)
        prefix = (j.concatenate([m,self.project(z)],1),valid,'reserved')
        def cond(tokens):
            a = jax.nn.softmax(self.query(tokens)@z.swapaxes(-1,-2)/z.shape[-1]**.5,axis=-1)
            return tokens+(self.gate.value*self.inject(a@z)).astype(tokens.dtype)
        return prefix,cond,z

    def respond(self,z,h,a,hidden):
        lo = j.asarray(self.lo)
        u = (a[...,:6]+1)*(j.asarray(self.hi)-lo+1e-6)/2+lo+h[:,-1:,:6]
        commands = j.concatenate([u,j.diff(u,axis=1,prepend=h[:,-2:-1,6:12])*20],-1)
        y = ResponseDecoder(*self.dims).apply(self.weights('decoder'),z.astype(j.bfloat16),commands)
        delta = self.residual(hidden.astype(j.float32))
        return y['velocity']+delta[...,:6],y['torque']+delta[...,6:]

    def loss(self,key,b,*,use_joint=True,torque_weight=.03):
        prefix,cond,z = self.encode(b.history,b.motion,use_joint)
        fm,h,t = self.expert.base.compute_loss(key,b.obs,b.actions,condition=cond,extra_prefix=prefix,
                                               physical_dims=7,return_hidden=True,train=False)
        v,tau = self.respond(z,b.history,b.actions,h)
        y = b.targets
        a = j.where(b.valid,fm,0.).sum()/b.valid.sum()
        speed = regression(v,y.velocity,y.velocity_ok & b.valid[...,None],t)
        torque = regression(tau,y.torque,y.torque_ok & b.valid[...,None],t)
        return a+.1*speed+torque_weight*torque,dict(action=a,velocity=speed,torque=torque)

    def predict(self,key,obs,history,motion,sensors,*,steps=10,use_joint=True,calibrated_torque=True):
        prefix,cond,z = self.encode(history,motion,use_joint)
        a,h = self.expert.base.sample_actions(key,obs,num_steps=steps,condition=cond,
                            extra_prefix=prefix,physical_dims=7,return_hidden=True)
        v,tau = self.respond(z,history,a,h)
        return dict(actions=a[...,:7],velocity=v,torque=tau)


def create_joint(key,scope,weights,small,path):
    cfg = replace(config(small),max_token_len=200)
    if not small:
        cfg = replace(cfg,action_expert_variant='gemma_300m',
                      paligemma_variant='gemma_2b_lora' if scope=='joint' else 'gemma_2b')
    k1,k2 = jax.random.split(key)
    base = cfg.create(k1) if weights is None else materialize(cfg.create,k1,weights)
    model = Joint(base,cfg,k2,physical_params(path,small),small)
    model.eval()
    return model
