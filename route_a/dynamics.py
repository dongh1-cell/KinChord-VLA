"""KinChord Base. The public encoder only consumes history; decoder sees proposed commands."""
from typing import NamedTuple
import flax.linen as nn
import jax
import jax.numpy as j
import numpy as np
import optax

DT = j.bfloat16
tri = np.triu_indices(6)
index = np.zeros((6,6),int)
index[tri] = index[tri[::-1]] = np.arange(21)


class Inputs(NamedTuple):
    nodes: j.ndarray
    edges: j.ndarray
    commands: j.ndarray


def prepare(rows,hidden,loads):
    """34 states up to t inclusive plus 20 new states. Last issued command is t-1."""
    hist = rows[:,:34]
    q = hist[:,2:,:6]
    vel = j.diff(hist[:,:,:6],axis=1)*20
    v = vel[:,1:]
    u = hist[:,1:-1,6:12]
    tau = hist[:,1:-1,12:18]
    grip = hist[:,2:,21:22]+j.zeros_like(q)
    measured = j.broadcast_to(loads[:,None,None],q.shape)
    node = j.stack([j.sin(q),j.cos(q),v,j.diff(vel,axis=1)*2,u,
                    (u-q)*20,j.diff(hist[:,:-1,6:12],axis=1)*20,
                    j.where(measured,tau,0.),measured,grip],-1)
    node = j.where(hidden[...,None],0.,node)
    node = j.concatenate([node,hidden[...,None]],-1)
    gv,gw,m = [hist[:,2:,i:i+21][...,index] for i in (29,50,71)]
    m = j.where(measured[...,None],m,0.)
    vv = v[...,None]*v[...,None,:]
    edge = j.stack([gv*5,gw,gv*vv,gw*vv,m*10],-1)
    edge = j.where((hidden[...,None]|hidden[...,None,:])[...,None],0.,edge)
    future = rows[:,33:53,6:12]
    # A masked history value must never reappear in decoder features.
    last = j.where(hidden[:,-1:],future[:,:1],u[:,-1:])
    cmd = j.concatenate([future,j.diff(future,axis=1,prepend=last)*20],-1)
    return Inputs(node,edge,cmd)


def dense(width,name):
    return nn.Dense(width,dtype=DT,name=name)


class Attention(nn.Module):
    heads: int

    @nn.compact
    def __call__(self,x,memory,bias=None):
        width = x.shape[-1]
        h = self.heads
        def project(a,name):
            return dense(width,name)(a).reshape(*a.shape[:-1],h,width//h)
        q,k,v = project(x,'q'),project(memory,'k'),project(memory,'v')
        s = j.einsum('bihd,bjhd->bhij',q,k,preferred_element_type=j.float32)*(width//h)**-.5
        p = nn.softmax(s if bias is None else s+bias,axis=-1).astype(DT)
        return dense(width,'out')(j.einsum('bhij,bjhd->bihd',p,v).reshape(x.shape))


class Block(nn.Module):
    heads: int

    @nn.compact
    def __call__(self,x,bias=None,memory=None):
        z = nn.LayerNorm(dtype=DT)(x)
        x = x+Attention(self.heads)(z,z,bias)
        if memory is not None:
            x = x+Attention(self.heads)(nn.LayerNorm(dtype=DT)(x),memory)
        z = nn.LayerNorm(dtype=DT)(x)
        return x+dense(x.shape[-1],'down')(nn.gelu(dense(x.shape[-1]*4,'up')(z)))


class KinChordEncoder(nn.Module):
    width: int = 512
    depth: int = 4
    heads: int = 8

    @nn.compact
    def __call__(self,nodes,edges):
        b,t,n,_ = nodes.shape
        d = self.width
        x = dense(d,'state')(nodes)
        for name,shape in [('time',(1,t,1,d)),('joint',(1,1,n,d))]:
            x += self.param(name,nn.initializers.normal(.02),shape).astype(DT)
        e = nn.gelu(dense(64,'edges')(edges))
        for i in range(self.depth):
            bias = dense(self.heads,f'bias{i}')(e).reshape(b*t,n,n,-1).transpose(0,3,1,2)
            x = Block(self.heads,name=f'spatial{i}')(x.reshape(b*t,n,d),bias)
            x = x.reshape(b,t,n,d).transpose(0,2,1,3).reshape(b*n,t,d)
            x = Block(self.heads,name=f'temporal{i}')(x)
            x = x.reshape(b,n,t,d).transpose(0,2,1,3)
        x = nn.LayerNorm(dtype=DT)(x)
        weights = nn.softmax(dense(1,'pool')(x).astype(j.float32),axis=1)
        local = (x*weights.astype(DT)).sum(1)
        global_token = Attention(self.heads)(local.mean(1,keepdims=True),local)
        return j.concatenate([local,global_token],1),x


class ResponseDecoder(nn.Module):
    width: int = 512
    depth: int = 4
    heads: int = 8

    @nn.compact
    def __call__(self,tokens,commands):
        h = commands.shape[1]
        z = dense(self.width,'command')(commands)
        z += self.param('time',nn.initializers.normal(.02),(1,h,self.width)).astype(DT)
        causal = j.triu(j.full((h,h),-1e9),1)
        for i in range(self.depth):
            z = Block(self.heads,name=f'response{i}')(z,causal,tokens)
        z = nn.LayerNorm(dtype=j.float32)(z)
        return {k:nn.Dense(w,name=k)(z) for k,w in
                [('velocity',6),('torque',6),('error',6),('xyz',3),('contact',1)]}


class Dynamics(nn.Module):
    width: int = 512
    depth: int = 4
    heads: int = 8

    @nn.compact
    def __call__(self,inputs):
        args = self.width,self.depth,self.heads
        tokens,x = KinChordEncoder(*args,name='encoder')(inputs.nodes,inputs.edges)
        y = ResponseDecoder(*args,name='decoder')(tokens,inputs.commands)
        y['reconstruct'] = nn.Dense(3,name='mask_head')(x.astype(j.float32))
        return y,tokens


def objective(model,params,rows,key,training):
    b = len(rows)
    k1,k2,k3 = jax.random.split(key,3)
    hidden = jax.random.bernoulli(k1,.15,(b,32,6)) & jax.random.bernoulli(k2,.5,(b,1,1))
    loads = jax.random.bernoulli(k3,.8,(b,))
    if not training:
        hidden,loads = j.zeros_like(hidden),j.ones_like(loads)
    pred,_ = model.apply({'params':params},prepare(rows,hidden,loads))
    q = rows[:,34:,:6]
    command = rows[:,33:-1,6:12]
    truth = dict(velocity=j.diff(rows[:,33:,:6],axis=1)*20,torque=rows[:,33:-1,12:18],
                 error=command-q,xyz=rows[:,34:,18:21])
    metrics = {}
    loss = 0.
    for name,scale in [('velocity',1.),('torque',1.),('error',15.),('xyz',4.)]:
        err = pred[name]-truth[name]
        metrics[name] = j.mean(j.abs(err))
        loss += optax.huber_loss(err*scale).mean()
    label = rows[:,33:-1,22:23]
    contact = optax.sigmoid_binary_cross_entropy(pred['contact'],label)
    metrics['contact_bce'] = contact.mean()
    loss += .05*(contact*(1+9*label)).mean()
    target = j.stack([rows[:,2:34,:6],j.diff(rows[:,1:34,:6],axis=1)*20,
                      rows[:,1:33,12:18]],-1)
    mask = optax.huber_loss(pred['reconstruct']-target).mean(-1)
    metrics['masked'] = (mask*hidden).sum()/j.maximum(1,hidden.sum())
    metrics['loss'] = loss+.15*metrics['masked']
    return metrics['loss'],metrics
