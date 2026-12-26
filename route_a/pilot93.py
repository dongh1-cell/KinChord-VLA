"""A small supervised readout to test sample and loss effects before any VLA fine-tuning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .build9a import ANCHORS
from .build92 import ROOT as RAW
from .feedback92 import WARM
from .motion_data import write
from .teach93 import ROOT,anchors

OUT=Path('outputs/study93/pilot')
TAGS={'original':RAW,'smooth':ROOT}


def feature(rgb,wrist,state,sent,tau,text):
    # Same inputs as at deployment. No frame, task ID, layout, target or contact score.
    def view(image):
        a=image.reshape(len(image),8,30,10,32,3)
        return a.mean((2,4),dtype=np.float32).reshape(len(image),-1)/255
    q=state[:,-1]
    return np.concatenate((view(rgb),view(wrist),q,text,(sent[:,-1]-q)*40,
         np.diff(state,axis=1).reshape(len(q),-1)*100,np.diff(sent,axis=1).reshape(len(q),-1)*100,
         tau.reshape(len(q),-1)),axis=1).astype('f')


def extract(job):
    root,rows,vocab=job
    ans=[]
    ts=np.asarray(ANCHORS)
    at=ts+WARM
    for row in rows:
        f=row['id']+'.npz'
        text=np.repeat(np.eye(len(vocab))[vocab.index(row['prompt'])][None],7,0)
        with np.load(root/'episodes'/f,allow_pickle=False) as d,np.load(root/'loads'/f,allow_pickle=False) as z:
            state=d['state'][at[:,None]+np.arange(-3,1),:6]
            sent=d['sent'][at[:,None]+np.arange(-3,0),:6]
            tau=z['interval_nm'][at[:,None]+np.arange(-3,0)]
            x=feature(d['overview'],d['wrist_d405'],state,sent,tau,text)
            step=ts[:,None]+np.arange(1,21)
            valid=step<=80
            labels=d['sent'][WARM+np.minimum(step,80)-1,:6]
            phase=np.zeros((7,20,4),'f')
            phase[...,2]=np.isin(step,(*anchors(row['task'],row['branch']),80))
            if row['task']=='brake':
                k=15 if row['branch']%4>=2 else 20
                phase[...,3]=((step>=k+2)&(step<=40))|(step>=42+k)
            ans.append((x,state[:,-1],sent,labels,valid,phase))
    return [np.stack(k).astype('f') for k in zip(*ans)]


def prepare(out,workers):
    out.mkdir(exist_ok=True,parents=True)
    raw=json.loads((RAW/'manifest.json').read_bytes())['episodes']
    vocab=sorted(set(r['prompt'] for r in raw if r['split']=='train'))
    write(out/'vocabulary.json',vocab)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag,root in TAGS.items():
            table=json.loads((root/'manifest.json').read_bytes())['episodes']
            for split in ('train','val'):
                rows=sorted([r for r in table if r['split']==split],key=lambda r:r['id'])
                results=pool.map(extract,[(root,rows[k:k+32],vocab) for k in range(0,len(rows),32)])
                data=[np.concatenate(l) for l in zip(*results)]
                assert np.isfinite(data[0]).all()
                np.savez(out/f'{tag}-{split}.npz',*data)
                print(tag,split,data[0].shape,flush=True)


def readout(params,x):
    import jax
    x=jax.nn.silu(x@params['w1']+params['b1'])
    x=jax.nn.silu(x@params['w2']+params['b2'])
    return ((x@params['wo']+params['bo'])*.08).reshape(len(x),20,6)


def getdata(p):
    with np.load(p,allow_pickle=False) as a:
        return [a[k].reshape((-1,)+a[k].shape[2:]) for k in a.files]


def train(out,epochs,seed):
    import jax
    import jax.numpy as j
    import optax
    from .learn93 import penalty,shape_terms
    from .physics93 import average
    val=getdata(out/'original-val.npz')
    initial=getdata(out/'original-train.npz')[0]
    mu=initial.mean(0)
    sd=initial.std(0).clip(.03)
    def norm(x):return np.clip((x-mu)/sd,-5,5)
    vx=norm(val[0])
    batch=128
    @jax.jit
    def score(params,x):
        return readout(params,x)
    tx=optax.adamw(optax.cosine_decay_schedule(.002,epochs*180,.08))
    def loss(params,data,weight):
        x,q,past,target,valid,phase=data
        valid=valid>0
        pred=q[:,None]+readout(params,x)
        # Identical paired windows in all four groups. No smoothing at inference.
        base=average(optax.huber_loss((pred-target)/.02),valid[...,None])
        h=j.zeros((len(x),4,12)).at[:,:3,6:12].set(past)
        terms=shape_terms(pred,target,h,valid,phase,j.zeros(len(x)),True)
        # The original 2x2 readout predates the separate absolute-boundary term.
        return base+weight*penalty(terms,boundary_weight=0.)
    @jax.jit
    def update(p,s,data,w):
        l,g=jax.value_and_grad(loss)(p,data,w)
        d,s=tx.update(g,s,p)
        return optax.apply_updates(p,d),s,l
    for tag in TAGS:
        tr=getdata(out/(tag+'-train.npz'))
        tr[0]=norm(tr[0])
        for shaped in (False,True):
            rng=np.random.default_rng(seed)
            name=tag+('-loss' if shaped else '-plain')+'-'+str(seed)
            p={}
            for label,m,n in [('1',len(mu),160),('2',160,128),('o',128,120)]:
                p['w'+label]=rng.normal(size=(m,n)).astype('f')*np.float32((1/m)**.5)
                p['b'+label]=np.zeros(n,'f')
            s=tx.init(p)
            for epoch in range(epochs):
                order=rng.permutation(len(tr[0])//7*6)
                k=(order//6)*7+(order%6)
                costs=[]
                for ix in np.stack([k,k+1],-1).reshape(-1,batch):
                    p,s,l=update(p,s,[a[ix] for a in tr],float(shaped)*600.)
                    costs.append(l)
                if not np.isfinite(np.asarray(costs)).all():
                    raise FloatingPointError(name)
            np.savez(out/(name+'.npz'),**p,mu=mu,sd=sd)
            x,q,past,target,valid,phase=val
            a=q[:,None]+np.asarray(score(p,vx))
            delta=np.abs(a-target)
            jerk=np.linalg.norm(np.diff(np.concatenate((past,a),axis=1),3,axis=1),axis=-1)/.05**3
            mask=valid.astype(bool)
            seam=jerk.reshape(-1,7,20)[:,1:,:3]
            overlap=a.reshape(-1,7,20,6)[:,:-1,12:]-a.reshape(-1,7,20,6)[:,1:,:8]
            stats=dict(tag=tag,shape=shaped,seed=seed,epochs=epochs,steps=epochs*180,
                val_joint_mae_rad=float(delta[mask].mean()),event_mae_rad=float(delta[mask & (phase[:,:,2]>0)].mean()),
                p95=float(np.percentile(jerk[mask],95)),boundary=float(np.median(seam,axis=(1,2)).mean()),
                overlap_mae_rad=float(np.mean(abs(overlap))))
            write(out/(name+'.json'),stats)
            print(name,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','fit'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=[9301,9302,9303])
    a=p.parse_args()
    if a.mode=='prepare':
        prepare(a.out,a.workers)
    else:
        for seed in a.seeds:
            train(a.out,a.epochs,seed)
