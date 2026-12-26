"""Simulated paired local interventions, for dynamics only. No action imitation."""
import os, json, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from pack97 import TASKS,root,OUT,check,digest,save,write_part,labels,manifest,PIN

TIMES={'brake':[12,36,48,60], 'eight':[24,36,48,60], 'drawer':[60,72],
       'push':[12,24,48,60], 'insert':[36,48,60,72], 'wipe':[12,24,36,48]}
SCALES=[.004,.008]
CACHE=OUT/'forks_v2'
def probe(row, sim):
    g,b,task=row['group'],row['branch'],row['task']
    k=TASKS.index(task)
    p=row['id']+'.npz'
    t=TIMES[task][(g+b%4)%len(TIMES[task])]
    axis=(g+3*(b%4)+k)%6
    amp=SCALES[(g//2+b%4)%2]
    at=10+t
    src=root('smooth93')
    check(digest(src/'episodes'/p)==row['sha256'] and digest(src/'loads'/p)==row['load_sha256'],p)
    with np.load(src/'episodes'/p,allow_pickle=False) as f, np.load(src/'loads'/p,allow_pickle=False) as z:
        u=f['sent'][10:].copy()
    from route_a.joint89 import history
    from route_a.pack93 import extend_history
    ys=[]
    histories=[]
    for sign in (-1,1):
        cmd=u.copy()
        cmd[t:t+5,axis]+=sign*amp*np.array([.25,.75,1,.75,.25])
        d,score=sim.run(g,b,mode='replay',replay=cmd,details=True)
        # Use this exact rollout's own history. Windows measurements are never spliced in.
        peak=np.abs(d['torque500'].reshape(-1,25,6)).max(1)
        h=history(d,at,d['interval_nm'].astype('f'),d['dynamics'][...,0])
        histories.append(extend_history(h,at,peak)[0])
        np.testing.assert_array_equal(d['sent'][10:],cmd)
        check(not any(w.number for w in sim.d.warning),'MuJoCo warning')
        y=labels(task,d,d['interval_nm'],at)
        check(np.isfinite(y).all(),p)
        ys.append(y)
    delta=ys[1][:,:6]-ys[0][:,:6]
    check(np.count_nonzero(delta)==5 and abs(delta[2,axis]-2*amp)<1e-6,p)
    np.testing.assert_array_equal(histories[0],histories[1])
    return t,axis,amp,np.stack(ys),histories[0]

def worker(job):
    from route_a.feedback92 import Simulator
    task,g,rows=job
    dest=CACHE/f'{task}_{g:02d}.npz'
    if dest.exists():
        return
    if Path('STOP').exists():
        raise SystemExit('STOP')
    sim=Simulator(task,render=False)
    try:
        records=[probe(r,sim) for r in rows]
        tt,axis,amps,y,h=map(np.stack,zip(*records))
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,t=tt,axis=axis,amp=amps,y=y,h=h)
        dest.with_suffix('.part').replace(dest)
    finally:
        sim.close()

def main():
    check(not (OUT/'forks.json').exists(),'already complete')
    CACHE.mkdir(exist_ok=True)
    proto=dict(script=digest(Path(__file__)),source=PIN['smooth93'],times=TIMES,amplitudes=SCALES,
               shape=[.25,.75,1,.75,.25],supervision='physics only')
    cfg=CACHE/'config.json'
    if cfg.is_file():
        check(json.loads(cfg.read_bytes())==proto,'changed run')
    else:
        save(cfg,proto)
    src=manifest('smooth93')
    jobs=[]
    for group in range(45):
        for task in TASKS:
            rows=sorted((r for r in src if r['task']==task and r['group']==group),key=lambda r:r['branch'])
            check([r['branch'] for r in rows]==list(range(8)),task)
            jobs.append((task,group,rows))
    with ProcessPoolExecutor(5,mp_context=get_context('spawn')) as pool:
        for i,_ in enumerate(pool.map(worker,jobs)):
            if (i+1)%30==0:
                print(i+1,'/ 270',flush=True)
    parts={}
    for split in ('train','val'):
        packed=[]
        for task,g,rows in jobs:
            if rows[0]['split']!=split: continue
            with np.load(CACHE/f'{task}_{g:02d}.npz',allow_pickle=False) as s:
                for b,(t,a,y) in enumerate(zip(s['t'],s['axis'],s['y'],strict=True)):
                    key=(TASKS.index(task),g,b,int(t))
                    for sign,v in zip((-1,1),y,strict=True):
                        idx=np.array([*key,int(a),sign],np.int32)
                        packed.append((s['h'][b],v,idx))
        check(len(packed)==(3840 if split=='train' else 480),split)
        write_part('fork97',split,packed,parts)
    save(OUT/'forks.json',dict(protocol=proto,parts=parts))
if __name__=='__main__':
    main()
