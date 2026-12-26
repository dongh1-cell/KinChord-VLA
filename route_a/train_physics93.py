"""Small matched physics-only fits, fixed training budget with unseen-layout validation."""
import argparse
from pathlib import Path

from flax import serialization
import jax
import numpy as np
import optax
from scipy.stats import rankdata

from .motion_data import digest,write
from .physics93 import Physical93,objective
from .pack93 import OUT


def fit(root,full,epochs,batch,seed):
    model=Physical93(full)
    def arrays(split):
        result=[]
        for tag in ('smooth','drag'):
            with np.load(root/(tag+'-'+split+'.npz'),allow_pickle=False) as a:
                result.append((a['history'],a['labels']))
        return tuple(np.concatenate(x) for x in zip(*result))
    h,y=arrays('train')
    hv,yv=arrays('val')
    tag='augmented' if full else 'reference'
    folder=root/tag if seed==9301 else root/str(seed)/tag
    folder.mkdir(exist_ok=True,parents=True)
    assert len(h)%batch==0 and len(hv)%batch==0
    params=model.init(jax.random.key(seed),h[:1],y[:1,:,:6])['params']
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(optax.cosine_decay_schedule(.002,epochs*len(h)//batch,.1)))
    state=tx.init(params)
    def loss(p,x,b):
        _,pred=model.apply({'params':p},x,b[:,:,:6])
        cost,m=objective(pred,x,b[:,:,6:12],b[:,:,12:18],b[:,:,22]>0,b[:,:,18],b[:,:,19]>0)
        return cost,(m,pred['contact'])
    @jax.jit
    def train(p,s,x,b):
        (val,_),g=jax.value_and_grad(loss,has_aux=True)(p,x,b)
        upd,s=tx.update(g,s,p)
        return optax.apply_updates(p,upd),s,val
    evaluate=jax.jit(loss)
    rng=np.random.default_rng(seed)
    records=[]
    best=np.inf
    for epoch in range(epochs+1):
        if epoch:
            costs=[]
            for i in rng.permutation(len(h)).reshape(-1,batch):
                params,state,c=train(params,state,h[i],y[i])
                costs.append(c)
            if not np.isfinite(np.asarray(costs)).all():
                raise FloatingPointError('Physical training loss')
        scores=[evaluate(params,hv[i:i+batch],yv[i:i+batch]) for i in range(0,len(hv),batch)]
        stats={k:float(np.mean([m[0][k] for _,m in scores])) for k in scores[0][1][0] if k!='contact_bce'}
        logits=np.concatenate([np.asarray(m[1]) for _,m in scores])
        mask=yv[:,:,19]>0
        actual=yv[:,:,18][mask]>0
        prob=logits[mask]
        n=actual.sum()
        stats['contact_auc']=float((rankdata(prob)[actual].sum()-n*(n+1)/2)/(n*(len(prob)-n)))
        stats['contact_bce']=float(np.mean(np.logaddexp(0.,prob)-actual*prob))
        stats['loss']=float(np.mean([a for a,_ in scores]))
        stats['epoch']=epoch
        print(tag,stats,flush=True)
        records.append(stats)
        if stats['loss']<best:
            best=stats['loss']
            (folder/'best.msgpack').write_bytes(serialization.to_bytes(params))
        write(folder/'fit.json',dict(full=full,epochs=epochs,batch=batch,seed=seed,train=len(h),val=len(hv),
            train_sha=[digest(root/(tag+'-train.npz')) for tag in ('smooth','drag')],
            records=records,best=digest(folder/'best.msgpack')))
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=OUT)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch',type=int,default=72)
    p.add_argument('--seed',type=int,default=9301)
    a=p.parse_args()
    for full in (True,False):
        fit(a.root,full,a.epochs,a.batch,a.seed)
