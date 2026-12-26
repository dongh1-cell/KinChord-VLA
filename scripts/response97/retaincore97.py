"""Train only the physics backbone. History, proposed commands and targets are separate."""
import json
import numpy as np
import jax
import jax.numpy as j
import optax
from scipy.special import expit
from pack97 import OUT, TASKS, digest, PIN, check
from route_a.dynamics import Dynamics, prepare
import guard97

MODEL=Dynamics()
BATCH=64
SEED=9701

def dataset(split):
    data, keys, hashes={},[],{}
    for tag in ('ready','forks','legacy'):
        meta=json.loads((OUT/(tag+'.json')).read_bytes())
        if tag=='ready':
            check(meta['inputs']==PIN,'inputs')
        for name,info in meta['parts'].items():
            source,p=name.split('-')
            if p!=split: continue
            path=OUT/(name+'.npz')
            hashes[name]=digest(path)
            check(hashes[name]==info['sha256'],name)
            with np.load(path,allow_pickle=False) as f:
                h,y,idx=f['h'],f['y'],f['index']
            check(len(h)==len(y)==len(idx)==info['windows'],name)
            check(h.shape[1:]==(34,92) and y.shape[1:]==(20,30),name)
            check(not h[:,-1,6:18].any() and not h[:,-1,23:29].any(),name)
            check(np.all(y[:,:,29]<=y[:,:,28]) and np.all(y[:,:,28]<=y[:,:,27]),name)
            if source=='replay':
                check(set(idx[:,3])==(set(range(8)) if split=='train' else {18,38}),name)
                check(not y[:,:,28:].any(),name)
                task=np.full(len(h),-1)
            else:
                check(np.all((idx[:,1]>=0)&(idx[:,1]<(40 if split=='train' else 45))),'layouts')
                check(split=='train' or idx[:,1].min()>=40,name)
                task=idx[:,0]
            if source=='fork97':
                check(np.array_equal(h[::2],h[1::2]) and np.all(idx[::2,-1]==-1) and np.all(idx[1::2,-1]==1),name)
                check(np.all(np.count_nonzero(y[::2,:,:6]-y[1::2,:,:6],axis=(1,2))==5),name)
            data[source]=(h,y,task)
            keys.extend([source]*len(h))
    check(set(data)=={'smooth93','drag92','feedback92','recovery93','fork97','replay'}|({'augment96'} if split=='train' else set()),split)
    h,y,task=map(np.concatenate,zip(*data.values()))
    return h,y,task,np.array(keys),hashes

def features(h,u,key=None,preserve=None):
    # Follow the D-F history mask, with no data from after the decision.
    mask=j.broadcast_to(h[:,:32,22:23]<=0,(len(h),32,6))
    loads=j.ones((len(h),),bool)
    artificial=j.zeros_like(mask)
    if key is not None:
        a,b,c=jax.random.split(key,3)
        artificial=(jax.random.bernoulli(a,.10,mask.shape) &
                    jax.random.bernoulli(b,.3,(len(h),1,1)) & ~mask)
        loads=jax.random.bernoulli(c,.9,(len(h),))
    if preserve is not None:
        artificial=artificial & ~preserve[:,None,None]
        loads=loads | preserve
    x=prepare(j.pad(h,((0,0),(0,20),(0,0))),mask|artificial,loads)
    prev=j.where(artificial[:,-1:],u[:,:1],h[:,-2:-1,6:12])
    cmd=j.concatenate([u,j.diff(u,axis=1,prepend=prev)*20],-1)
    return x._replace(commands=cmd),artificial

def cost(params,h,y,key):
    x,hidden=features(h,y[:,:,:6],key,y[:,0,30]>0)
    pred,_=MODEL.apply({'params':params},x)
    valid=y[:,:,27]
    def avg(z,m):
        return (z*m).sum()/j.maximum(1.,m.sum())
    def term(k,t,scale):
        return avg(optax.huber_loss((pred[k]-t)*scale).mean(-1),valid)
    vel=term('velocity',y[:,:,6:12],4.)
    tau=term('torque',y[:,:,12:18],1.)
    err=term('error',y[:,:,:6]-y[:,:,18:24],15.)
    xyz=term('xyz',y[:,:,24:27],5.)
    ce=avg(optax.sigmoid_binary_cross_entropy(pred['contact'][:,:,0],y[:,:,29]),y[:,:,28])
    recon=j.stack([h[:,2:34,:6],j.diff(h[:,1:34,:6],axis=1)*20,h[:,1:33,12:18]],-1)
    masked=avg(optax.huber_loss(pred['reconstruct']-recon).mean(-1),hidden)
    # Regularize against frozen source forecasts on original TRAIN rows only.
    def match(k,col,width,scale):
        loss=optax.huber_loss((pred[k]-y[:,:,col:col+width])*scale).mean(-1)
        return avg(loss,y[:,:,30]*valid)
    consistency=match('velocity',31,6,7.)+match('torque',37,6,3.)+match('xyz',43,3,8.)
    return vel+tau+err+xyz+.015*ce+.06*masked+.65*consistency

@jax.jit
def predict(p,h,u):
    x,_=features(h,u)
    y,tokens=MODEL.apply({'params':p},x)
    return {k:v for k,v in y.items() if k!='reconstruct'},tokens

def metrics(pred,y):
    valid=y[:,:,27].astype(bool)
    target=dict(velocity=y[:,:,6:12],torque=y[:,:,12:18],
                xyz=y[:,:,24:27],error=y[:,:,:6]-y[:,:,18:24])
    m={'windows':len(y),'valid':int(valid.sum())}
    for k,v in target.items():
        delta=pred[k]-v
        m[k]=float(np.abs(delta[valid]).mean(dtype='d'))
        if k=='xyz':
            m['tcp_mm']=float(np.linalg.norm(delta[valid],axis=-1).mean(dtype='d')*1000)
    measured=y[:,:,28].astype(bool)&valid
    if measured.any():
        z=pred['contact'][:,:,0][measured]
        truth=y[:,:,29][measured]
        m.update(contact_bce=float(np.mean(np.logaddexp(0,z)-z*truth)),
                 brier=float(np.mean((expit(z)-truth)**2)),n_contact=len(z))
    return m

def evaluate(p,data,keep=False):
    h,y,task,src,_=data
    pieces=[]
    for start in range(0,len(h),BATCH):
        guard97.check()
        ix=np.arange(start,start+BATCH)%len(h)
        preds,z=predict(p,h[ix],y[ix,:,:6])
        pieces.append(jax.device_get(preds))
        if start==0:
            check(z.shape==(BATCH,7,512) and np.isfinite(np.asarray(z,dtype='f')).all(),'token shape')
    out=jax.tree.map(lambda *a:np.concatenate(a)[:len(h)],*pieces)
    def report(ix):
        return metrics({k:v[ix] for k,v in out.items()},y[ix])
    groups={n:report(src==n) for n in sorted(set(src))}
    groups['tasks']=report(src!='replay')
    groups['natural']=report((src!='replay')&(src!='fork97'))
    groups['by_task']={n:report((task==k)&(src!='fork97')) for k,n in enumerate(TASKS)}
    f=src=='fork97'
    diffs={}
    for k,r in [('velocity',slice(6,12)),('torque',slice(12,18))]:
        obs=y[f,:5,r]
        effect=obs[1::2]-obs[::2]
        est=out[k][f,:5]
        diffs[k+'_delta_mae']=float(np.abs(est[1::2]-est[::2]-effect).mean())
        diffs[k+'_zero_mae']=float(np.abs(effect).mean())
    groups['paired']=diffs
    json.dumps(groups,allow_nan=False)
    return (groups,out) if keep else groups


def teacher_targets(p,h,y,src):
    replay=np.flatnonzero(src=='replay')
    check(len(replay)==6400 and len(replay)%BATCH==0,'replay count')
    ext=np.zeros((len(y),20,16),np.float32)
    for ix in replay.reshape(-1,BATCH):
        guard97.check()
        preds=jax.device_get(predict(p,h[ix],y[ix,:,:6])[0])
        ext[ix,:,0]=1.
        ext[ix,:,1:]=np.concatenate([preds[k] for k in ('velocity','torque','xyz')],axis=-1)
    check(np.isfinite(ext).all(),'teacher')
    return np.concatenate([y,ext],axis=-1)
