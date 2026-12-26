"""Causal joint dynamics add-on. No goals, scene IDs or contact labels in the encoder."""
from pathlib import Path
import flax.linen as nn
from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax

from .dynamics import index

DAMP=(3.,3.,3.,1.2,1.2,1.2)
WIDTH=48


def observations(h,full=True):
    q=h[:,2:,:6]
    v=j.diff(h[:,:,:6],axis=1)*20.
    acc=j.diff(v,axis=1)*20.
    v=v[:,1:]
    u=h[:,1:-1,6:12]
    tau=h[:,1:-1,12:18]
    # A differentiated feature requires three actual state readings.
    valid=h[:,:-2,22:23]>0
    mass=h[:,2:,71:92][...,index]
    inertial=mass*acc[...,None,:]
    residual=tau-v*j.array(DAMP)-inertial.sum(-1)
    delta=j.diff(h[:,:-1,12:18],axis=1)
    power=tau*v
    measured=h[:,1:-1,18:19]+j.zeros_like(tau)
    peak=h[:,1:-1,23:29]*measured
    motor=j.stack((j.sin(q),j.cos(q),v*5,(u-q)*50,j.diff(h[:,:-1,6:12],axis=1)*80,tau),-1)
    additions=j.stack((acc*.3,residual,delta,power*4,peak,measured),-1)
    node=j.concatenate((motor,additions if full else j.zeros_like(additions)),axis=-1)
    # Directed edge i <- j: inertial contribution and delayed motor-response products.
    gv=h[:,2:,29:50][...,index]
    gr=h[:,2:,50:71][...,index]
    prior=j.diff(h[:,:-1,6:12],axis=1)*20
    past=j.pad(prior[:,:-1],((0,0),(1,0),(0,0)))*j.pad(valid[:,:-1],((0,0),(1,0),(0,0)))
    impulse=(v[..., :,None]*past[...,None,:])*20
    cross=residual[..., :,None]*v[...,None,:]*4
    edge=j.stack((5*gv,gr,mass*10,inertial*5,impulse,cross),axis=-1)
    if not full:
        edge=edge.at[...,3:].set(0)
    return (j.where(valid[...,None],j.clip(node,-8,8),0.),
            j.where(valid[...,None,None],j.clip(edge,-8,8),0.),valid)


class Physical93(nn.Module):
    full:bool=True

    @nn.compact
    def __call__(self,h,u=None):
        node,edge,valid=observations(h,self.full)
        # Pair aggregation preserves the identity of the source axis.
        x=j.concatenate([node,edge.reshape(*node.shape[:-1],-1)],axis=-1)
        x=nn.silu(nn.Dense(24,name='relation')(x))*valid[...,None]
        pooled=x.sum(1)/j.maximum(1,valid.sum(1))[...,None]
        recent=x[:,-4:].transpose(0,2,1,3).reshape(len(h),6,-1)
        z=nn.silu(nn.Dense(WIDTH,name='joint')(j.concatenate((pooled,recent),-1)))
        z=j.concatenate((z,z.mean(1,keepdims=True)),axis=1)
        if u is None:
            return z
        # Every forecast step sees just the proposed commands up through that step.
        du=j.diff(u,axis=1,prepend=h[:,-2:-1,6:12])*20
        change=u-h[:,-1:,:6]
        lag=j.pad(du[:,:-1],((0,0),(1,0),(0,0)))
        ctx=nn.Dense(64,name='context')(z.reshape(len(z),-1))
        act=j.concatenate((du*5,lag*5,change*5),-1)
        y=nn.silu(nn.Dense(64,name='condition')(act)+ctx[:,None])
        y=nn.Dense(13,name='response')(nn.silu(nn.Dense(64)(y)))
        return z,dict(velocity=y[...,:6]*.2,torque=y[...,6:12],contact=y[...,12])


def read_params(path,full=True):
    ref=Physical93(full).init(jax.random.key(0),j.zeros((1,34,92)),j.zeros((1,20,6)))['params']
    if path is None:
        return ref
    return serialization.from_bytes(ref,Path(path).read_bytes())


def average(x,mask):
    mask=j.broadcast_to(mask,x.shape)
    return j.where(mask,x,0).sum()/j.maximum(mask.sum(),1)


def acceleration(v,h):
    return j.diff(v,axis=1,prepend=(h[:,-1:,:6]-h[:,-2:-1,:6])*20)*20


def objective(pred,h,v,tau,valid,contact,contact_ok):
    live=valid[...,None]
    a=acceleration(pred['velocity'],h)-acceleration(v,h)
    amask=live & j.concatenate((h[:,-3:-2,22:23]>0,live[:,:-1]),axis=1)
    err_v=pred['velocity']-v
    err_t=pred['torque']-tau
    ok=valid & contact_ok
    ce=optax.sigmoid_binary_cross_entropy(pred['contact'],contact)
    av=average(optax.huber_loss(err_v*10),live)
    at=average(optax.huber_loss(err_t*2),live)
    aa=average(optax.huber_loss(a),amask)
    ac=average(ce,ok)
    return av+.5*at+.12*aa+.1*ac,dict(velocity=average(abs(err_v),live),
                 torque=average(abs(err_t),live),acceleration=average(abs(a),amask),contact_bce=ac)
