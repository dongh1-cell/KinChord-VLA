"""Evaluate the compact readout on both teacher distributions and in closed loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy.special import expit
from .eval9 import stability, TASKS
from .feedback92 import Simulator
from .motion_data import write,digest
from .pilot93 import feature,getdata,OUT


def load(path):
    with np.load(path,allow_pickle=False) as d:
        p=dict(d)
    def predict(x):
        x=np.clip((x-p['mu'])/p['sd'],-5,5)
        for k in ('1','2'):
            x=x@p['w'+k]+p['b'+k]
            x=x*expit(x)
        return ((x@p['wo']+p['bo'])*.08).reshape(len(x),20,6)
    return predict


def held(predict,val):
    x,q,past,target,valid,phase=val
    a=q[:,None]+predict(x)
    delta=np.abs(a-target)
    jerk=np.linalg.norm(np.diff(np.concatenate((past,a),axis=1),3,axis=1),axis=-1)/.05**3
    mask=valid.astype(bool)
    seam=jerk.reshape(-1,7,20)[:,1:,:3]
    overlap=a.reshape(-1,7,20,6)[:,:-1,12:]-a.reshape(-1,7,20,6)[:,1:,:8]
    return dict(val_joint_mae_rad=float(delta[mask].mean()),event_mae_rad=float(delta[mask & (phase[:,:,2]>0)].mean()),
                p95=float(np.percentile(jerk[mask],95)),boundary=float(np.median(seam,axis=(1,2)).mean()),
                overlap_mae_rad=float(np.mean(abs(overlap))))


def rollout(job):
    name,task=job
    path=OUT/(name+'.npz')
    receipt=OUT/(name+'-'+task+'-closed.json')
    if receipt.exists() and json.loads(receipt.read_bytes())['sha']==digest(path):
        return
    predict=load(path)
    vocab=json.loads((OUT/'vocabulary.json').read_bytes())
    sim=Simulator(task,render=True)
    rows=[]
    try:
        low,high=sim.m.actuator_ctrlrange[:6].T
        for g in range(40,45):
            for b in range(8):
                clipped=0
                def policy(t,prompt,image,wrist,state,sent,edges,tau,mass):
                    nonlocal clipped
                    text=np.eye(len(vocab))[vocab.index(prompt)][None]
                    x=feature(image[None],wrist[None],state[None,-4:,:6],sent[None,-3:,:6],tau[None,-3:],text)
                    q=state[-1,:6]+predict(x)[0]
                    u=q.clip(low,high)
                    clipped+=int(np.any(u!=q,axis=-1)[:min(12,80-t)].sum())
                    return np.c_[u,np.full(20,np.clip(state[-1,6],0.,1000.))]
                data,s=sim.run(g,b,mode='policy',policy=policy,details=False)
                rows.append(dict(g=g,b=b,task=task,clipped=clipped,**s,**stability(data)))
    finally:
        sim.close()
    write(receipt,dict(sha=digest(path),rows=rows))
    print(name,task,sum(x['success'] for x in rows),flush=True)


def evaluate(seeds,workers):
    names=[f'{tag}-{loss}-{seed}' for tag in ('original','smooth')
           for loss in ('plain','loss') for seed in seeds]
    held_stats={}
    for name in names:
        predict=load(OUT/(name+'.npz'))
        held_stats[name]={tag:held(predict,getdata(OUT/(tag+'-val.npz'))) for tag in ('original','smooth')}
        ref=json.loads((OUT/(name+'.json')).read_bytes())
        for k,v in held_stats[name]['original'].items():
            np.testing.assert_allclose(v,ref[k],rtol=1e-4,atol=1e-6)
    write(OUT/'held.json',held_stats)
    if workers:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(rollout,[(name,t) for seed in seeds for t in TASKS for name in names if name.endswith(str(seed))]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[9301,9302,9303])
    p.add_argument('--workers',type=int,default=6)
    evaluate(**vars(p.parse_args()))
