"""Native pi05 flow with optional, physical-unit trajectory and response supervision."""
from functools import lru_cache
from typing import NamedTuple
import flax.nnx as nnx
import jax
import jax.numpy as j
import numpy as np
import optax

from .dynamics import KinChordEncoder,prepare
from .fair91 import FairJoint
from .kinchord import regression
from .physics93 import Physical93,WIDTH,read_params,objective,average,acceleration


class Supervision(NamedTuple):
    velocity: object
    velocity_ok: object
    torque: object
    torque_ok: object
    phase: object


@lru_cache(None)
def geometry():
    import mujoco as mj
    from .environment import build_pick_place_xml
    m=mj.MjModel.from_xml_string(build_pick_place_xml())
    offsets,rotations,signs=[],[],[]
    for i in range(6):
        body=m.body('link'+str(i+1)).id
        assert m.jnt_bodyid[i]==body and np.allclose(m.jnt_pos[i],0)
        assert np.allclose(m.jnt_axis[i,:2],0) and abs(m.jnt_axis[i,2])==1.
        mat=np.empty(9)
        mj.mju_quat2Mat(mat,m.body_quat[body])
        rotations.append(mat.reshape(3,3).astype('f'))
        offsets.append(m.body_pos[body].astype('f'))
        signs.append(float(m.jnt_axis[i,2]))
    return offsets,rotations,signs,m.body('tool0').pos.astype('f')


def fk(q):
    offset,rot,sign,tool=geometry()
    R=j.eye(3)
    p=0.
    for i in range(6):
        p=p+R@j.array(offset[i])
        a=q[...,i]*sign[i]
        c,s=j.cos(a),j.sin(a)
        z=j.zeros_like(c)
        rz=j.stack([c,-s,z,s,c,z,z,z,z+1.],-1).reshape(*c.shape,3,3)
        R=R@j.array(rot[i])@rz
    return p+R@j.array(tool)


def shape_terms(pred,expert,history,valid,phase,time,paired):
    """Targets use actual past sends. All supervised steps are in absolute joint radians."""
    w=(1.-time[:,None])**2
    def diff(q,n):
        return j.diff(j.concatenate((history[:,-n-1:-1,6:12],q),1),n=n,axis=1)
    def cost(x,mask=valid):
        return average(optax.huber_loss(x).mean(-1)*w,mask)
    delta=diff(pred,1)
    delta_ref=diff(expert,1)
    d3,ref3=diff(pred,3),diff(expert,3)
    # Matching a derivative alone cancels the shared history. Also penalize the
    # live boundary directly, downweighting required changes at marked events.
    excess=jax.nn.relu(abs(d3)-abs(ref3)-.00025)
    start=j.arange(pred.shape[1])[None,:]<3
    jerk=cost(excess/.006)
    seam=cost((d3-ref3)/.006,valid & start)
    velocity=cost((delta-delta_ref)/.01)
    event=phase[...,2]>0
    hold=phase[...,3]>0
    boundary=cost(d3*j.where(event,.2,1.)[...,None]/.006,valid & start)
    pose=cost((fk(pred)-fk(expert))/.01,valid & (event|hold))
    stop=cost((delta-delta_ref)/.002,valid & hold)
    overlap=j.array(0.)
    if paired:
        # Consecutive anchor pairs are collated in the same order. Tail padding never contributes.
        mismatch=pred[::2,12:]-pred[1::2,:8]
        mask=valid[::2,12:] & valid[1::2,:8]
        reliability=j.minimum(w[::2],w[1::2])
        overlap=average(optax.huber_loss(mismatch/.01).mean(-1)*reliability,mask)
    return dict(jerk=jerk,seam=seam,boundary=boundary,slope=velocity,pose=pose,hold=stop,overlap=overlap)


def penalty(terms,*,boundary_weight=6.e-6):
    weights=dict(jerk=2.e-5,seam=3.e-5,boundary=boundary_weight,slope=4.e-5,pose=8.e-5,hold=2.e-5,overlap=5.e-5)
    return sum(weights[k]*terms[k] for k in weights)


def clean_estimate(base,key,actions,hidden,time):
    # Duplicate only the RNG draw and final linear projection of the pinned OpenPI implementation.
    noise=jax.random.normal(jax.random.split(key,3)[1],actions.shape)
    t=time[...,None,None]
    return (1.-t)*actions+t*(noise-base.action_out_proj(hidden))


class SmoothJoint(FairJoint):
    def __init__(self,key,weights,small,path,physical93=None,*,paired=True,shape=True):
        super().__init__(key,weights,small,path)
        self.paired=paired
        self.shape_loss=shape
        self.extended=physical93 is not None
        if self.extended:
            extra=read_params(physical93)
            self.extra=jax.tree.map(nnx.Param,extra)
            self.fuse=nnx.Linear(WIDTH,self.dims[0],use_bias=False,
                kernel_init=jax.nn.initializers.zeros,rngs=nnx.Rngs(jax.random.fold_in(key,93)))

    def extra_weights(self):
        return {'params':jax.tree.map(lambda x:x.value,self.extra,is_leaf=lambda a:isinstance(a,nnx.Param))}

    def encode(self,h,motion=None,use_joint=True):
        if not self.extended:
            return super().encode(h,motion,use_joint)
        hidden=j.broadcast_to(h[:,:32,22:23]<=0,(len(h),32,6))
        x=prepare(j.pad(h,((0,0),(0,20),(0,0))),hidden,j.ones(len(h),bool))
        z,_=KinChordEncoder(*self.dims).apply(self.weights('encoder'),x.nodes,x.edges)
        z=z.astype(j.float32)+self.fuse(Physical93().apply(self.extra_weights(),h))
        prefix=(self.project(z),j.full((len(h),7),use_joint),'reserved')
        def cond(tokens):
            a=jax.nn.softmax(self.query(tokens)@z.swapaxes(-1,-2)/z.shape[-1]**.5,axis=-1)
            return tokens+(self.gate.value*self.inject(a@z)).astype(tokens.dtype)
        return prefix,cond,z

    def absolute(self,x,h):
        lo=j.asarray(self.lo)
        return (x[...,:6]+1)*(j.asarray(self.hi)-lo+1.e-6)/2+lo+h[:,-1:,:6]

    def loss(self,key,b,*,use_joint=True,torque_weight=.03):
        prefix,cond,z=self.encode(b.history,use_joint=use_joint)
        base=self.expert.base
        fm,hidden,time=base.compute_loss(key,b.obs,b.actions,train=False,condition=cond,
                                         extra_prefix=prefix,return_hidden=True)
        action=average(fm,b.valid)
        v,tau=self.respond(z,b.history,b.actions,hidden)
        y=b.targets
        speed=regression(v,y.velocity,y.velocity_ok & b.valid[...,None],time)
        torque=regression(tau,y.torque,y.torque_ok & b.valid[...,None],time)
        total=action+.1*speed+torque_weight*torque
        metrics=dict(action=action,velocity=speed,torque=torque)
        actual=self.absolute(b.actions,b.history)
        if self.shape_loss:
            estimate=self.absolute(clean_estimate(base,key,b.actions,hidden,time),b.history)
            terms=shape_terms(estimate,actual,b.history,b.valid,y.phase,time,self.paired)
            extra=penalty(terms)
            total+=extra
            metrics.update(terms,shape_loss=extra)
        if self.extended:
            # The original 43M decoder still receives a gradient through predicted acceleration.
            a=acceleration(v,b.history)-acceleration(y.velocity,b.history)
            ok=b.valid[...,None] & y.velocity_ok
            prev=j.broadcast_to(b.history[:,-3:-2,22:23]>0,ok[:,:1].shape)
            ok=ok & j.concatenate((prev,ok[:,:-1]),1)
            acc=average(optax.huber_loss(a)*(1-time[:,None,None])**2,ok)
            _,out=Physical93().apply(self.extra_weights(),b.history,actual)
            aux,stats=objective(out,b.history,y.velocity,y.torque,b.valid,y.phase[:,:,0],y.phase[:,:,1]>0)
            total+=.00015*acc+.0002*aux
            metrics.update(acceleration=acc,physics93=aux,contact=stats['contact_bce'])
        return total,metrics

    def predict(self,key,obs,history,motion,sensors,**kwargs):
        y=super().predict(key,obs,history,motion,sensors,**kwargs)
        y['acceleration']=acceleration(y['velocity'],history)
        if self.extended:
            _,out=Physical93().apply(self.extra_weights(),history,self.absolute(y['actions'],history))
            y['contact']=jax.nn.sigmoid(out['contact'])
        return y
