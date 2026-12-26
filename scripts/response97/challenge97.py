"""Post-selection physical stress probes. Validation layouts only, no training."""
from pathlib import Path
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pack97 import OUT, TASKS, labels, check, root, digest, manifest, save

TIMES={'brake':[12,36,48,60], 'eight':[24,36,48,60], 'drawer':[60,72],
       'push':[12,24,48,60], 'insert':[36,48,60,72], 'wipe':[12,24,36,48]}
SCALES=[.004,.008]
CACHE=OUT/'forks_v2'
def probe(row, sim):
    g,b,task=row['group'],row['branch'],row['task']
    k=TASKS.index(task)
    p=row['id']+'.npz'
    t=TIMES[task][(g+b%4)%len(TIMES[task])]
    axis=(g+3*(b%4)+k+1)%6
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


def run(task):
    import route_a
    route_a.__path__.append(str(Path('generator96/route_a').resolve()))
    from generator96.augment96 import base,retime,exit_metrics
    from route_a.joint89 import history
    from route_a.pack93 import extend_history
    rows=[r for r in manifest('smooth93') if r['task']==task and r['split']=='val']
    sim=base.Simulator(task,render=False)
    data=[]
    try:
        for row in rows:
            if Path('STOP').exists():raise RuntimeError('STOP')
            b,g=row['branch'],row['group']
            check(40<=g<=44,'held out')
            t,a,amp,ys,h=probe(row,sim)
            for sign,y in zip([-1,1],ys):
                data.append(('other_axis',task,g,b,t,sign,a,amp,h,y,0,0))
            if task not in ('brake','eight','drawer'):continue
            p=root('smooth93')/'episodes'/(row['id']+'.npz')
            clean=base.read_arrays(p,row['sha256'])
            cases=[]
            if task=='drawer':
                for mode in ('pressed','rim'):
                    cases.append((mode,72,0,0,retime(clean['sent'],mode)))
            else:
                for t in (36,48):
                    size=({'brake':{36:8.,48:16.},'eight':{36:16.,48:20.}})[task][t]
                    arg=base.offset(sim,clean,dict(row,branch=b%4),t)
                    arg['delta_rad']=(np.array(arg['delta_rad'])*size/arg['target_mm']).tolist()
                    for sign in (-1,1):
                        cases.append((task+str(t),t,sign,size,base.commands(clean['sent'],arg,t,sign)))
            for tag,t,sign,size,cmd in cases:
                at=10+t
                d,score=sim.run(g,b,mode='replay',replay=cmd)
                check(not any(w.number for w in sim.d.warning),'simulator')
                np.testing.assert_array_equal(cmd,d['sent'][10:])
                if task=='drawer':
                    check(exit_metrics(d,tag,score)['intended_state'],'drawer state')
                else:
                    deviation=1000*np.linalg.norm(d['tcp'][at]-clean['tcp'][at])
                    check(.7*size<deviation<1.3*size,'magnitude')
                peak=np.abs(d['torque500'].reshape(-1,25,6)).max(1)
                h=history(d,at,d['interval_nm'].astype('f'),d['dynamics'][...,0])
                h=extend_history(h,at,peak)[0]
                y=labels(task,d,d['interval_nm'],at)
                data.append((tag,task,g,b,t,sign,-1,size,h,y,0 if task=='drawer' else float(deviation),int(score['success'])))
    finally:
        sim.close()
    return data

if __name__=='__main__':
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        data=[v for part in pool.map(run,TASKS) for v in part]
    tag,task,g,b,t,s,a,amp,h,y,dr,ok=map(np.stack,zip(*data,strict=True))
    check(len(y)==880 and np.isfinite(h).all() and np.isfinite(y).all(),'complete')
    dest=Path('datasets/diagnostic97.npz')
    with dest.open('xb') as f:
        np.savez(f,tag=tag,task=task,g=g,b=b,t=t,sign=s,axis=a,amp=amp,h=h,y=y,dr=dr,ok=ok)
    report=dict(sha256=digest(dest),script=digest(Path(__file__)),split='val',groups=sorted(set(g.tolist())),strata={})
    for k in sorted(set(tag.tolist())):
        ix=tag==k
        report['strata'][k]=dict(n=int(ix.sum()),signed_delta_mm=float(np.median(dr[ix])) if dr[ix].any() else None,
                              expert_pass=int(ok[ix].sum()) if k!='other_axis' else None)
    save(Path('reports/diagnostic97.json'),report)
    print(report)
