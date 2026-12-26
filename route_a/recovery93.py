"""Simulation-only off-trajectory examples. Never supervise the deliberate push off course."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .build92 import save
from .feedback92 import Simulator,WARM
from .motion_data import write,digest
from .teach93 import ROOT as CLEAN,future_labels

ROOT=Path('datasets/alicia_m_recovery93')


def commands(source,r):
    # Pose displacement rises before the third anchor, then releases smoothly.
    # Equal direction and amplitude for both loads of a pair.
    rng=np.random.default_rng([9319,r['group'],r['branch']%4,int(r['task']=='brake')])
    direction=rng.normal(size=3)
    offset=np.r_[direction/np.linalg.norm(direction)*rng.uniform(.012,.027),np.zeros(3)]
    t=np.arange(1,81)
    x=np.clip(np.minimum((t-16)/8,(34-t)/10),0.,1.)
    z=x**3*(10-15*x+6*x*x)
    u=source[WARM:].copy()
    u[:,:6]+=z[:,None]*offset
    return u


def worker(job):
    task,rows=job
    sim=Simulator(task,render=True)
    try:
        ans=[]
        for r in rows:
            name=r['id']+'.npz'
            p=CLEAN/'episodes'/name
            if digest(p)!=r['sha256']:
                raise ValueError(p)
            with np.load(p,allow_pickle=False) as d:
                src=d['sent']
                ref=d['tcp']
            u=commands(src,r)
            data,result=sim.run(r['group'],r['branch'],mode='replay',replay=u)
            err=np.linalg.norm(data['tcp'][WARM:]-ref[WARM:],axis=1)*1000
            if not np.all(np.isfinite(err)) or err[36]>.5:
                raise ValueError((name,err[36]))
            y=future_labels(data,task)
            for k in ('interval_nm','dynamics'):
                y[k]=data.pop(k).astype('f')
            sha=save(ROOT/'episodes'/name,data)
            y['parent']=np.array(sha)
            load_sha=save(ROOT/'loads'/name,y)
            ans.append(dict(r,id='recover_'+r['id'],source_id=r['id'],source_sha=r['sha256'],
                 sha256=sha,load_sha256=load_sha,metrics=result,accepted=bool(result['success']),
                 offset24_mm=float(err[24]),offset36_mm=float(err[36]),supervised_anchors=[24,36]))
        return ans
    finally:
        sim.close()


def build(workers):
    m=json.loads((CLEAN/'manifest.json').read_bytes())
    if ROOT.exists() and any(ROOT.iterdir()):
        raise ValueError('Recovery root already populated')
    for name in ('episodes','loads'):
        (ROOT/name).mkdir(exist_ok=True,parents=True)
    jobs=[]
    for task in ('brake','eight'):
        selected=[r for r in m['episodes'] if r['task']==task and r['split']!='test']
        for k in range(0,len(selected),20):
            jobs.append((task,selected[k:k+20]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for z in pool.map(worker,jobs) for r in z]
    assert len(rows)==len({r['id'] for r in rows})==720
    stat={}
    for part in ('train','val'):
        subset=[r for r in rows if r['split']==part]
        stat[part]=dict(total=len(subset),full_pass=sum(r['accepted'] for r in subset),
            median_offset24_mm=float(np.median([r['offset24_mm'] for r in subset])),
            max_offset36_mm=max(r['offset36_mm'] for r in subset))
    write(ROOT/'manifest.json',dict(parent=digest(CLEAN/'manifest.json'),source=digest(Path(__file__)),
        version='recovery93-v1',statistics=stat,episodes=rows))
    print(stat)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    build(**vars(p.parse_args()))
