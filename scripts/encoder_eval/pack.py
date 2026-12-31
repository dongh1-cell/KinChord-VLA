"""Build causal, grouped diagnostics. Use only official training and validation layouts."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from pack97 import root, manifest, labels, TASKS, digest, PIN
from route_a.joint89 import history
from route_a.pack93 import extend_history

OUT=Path("outputs/encoder_eval")
OUT.mkdir(parents=True,exist_ok=True)

def emit(name, rows):
    values={k:np.stack(v) for k,v in zip(rows[0],zip(*(r.values() for r in rows)),strict=True)}
    for v in values.values():
        if v.dtype.kind=='f': assert np.isfinite(v).all()
    g=values['g']
    assert g.min()>=0 and g.max()<=44
    assert not values['h'][:,-1,6:18].any()
    assert values['h'].shape[1:]==(34,92)
    tmp=OUT/(name+'.tmp.npz')
    np.savez(tmp,**values)
    tmp.replace(OUT/(name+'.npz'))
    print(name,len(rows),sum(g<40),sum(g>=40),flush=True)

def build():
    samples=[]
    timeline=[]
    events=[]
    anchors=(24,36,48,60,72)
    clean={}
    for source in ['smooth93','drag92','recovery93']:
        folder=root(source)
        for r in manifest(source):
            g,b,task=r['group'],r['branch'],r['task']
            if g>=45: continue
            assert r['split']==('train' if g<40 else 'val')
            k=TASKS.index(task)
            drag=source=='drag92'
            rec=source=='recovery93'
            stem=r.get('source_id',r['id'])
            path=folder/'episodes'/(stem+'.npz')
            z=folder/'loads'/path.name
            assert digest(path)==r['sha256'] and digest(z)==r['load_sha256']
            with np.load(path,allow_pickle=False) as f,np.load(z,allow_pickle=False) as a:
                assert str(a['parent'])==r['sha256']
                d={n:f[n] for n in ['sent','state','tcp','edges','force500'] if n in f}
                tau=a['interval_nm']
                mass=a['dynamics'][...,0]
                peak=None if drag else a['torque_peak']
            def one(t,kind):
                at=t+(33 if drag else 10)
                h=extend_history(history(d,at,tau,mass),at,peak)[0]
                y=labels(task,d,tau,at)
                # Label contact over the last COMPLETED interval only.
                force=d['force500'][(at-1)*25:at*25,0].mean() if k>=3 else -1.
                # RMS joint speed during two consecutive 150 ms intervals.
                speed=np.sqrt(np.mean((20*np.diff(h[-7:,:6],axis=0))**2,axis=1))
                v0,v1=speed[:3].mean(),speed[3:].mean()
                motion=0 if v1<.015 else (1 if v1-v0>.015 else (2 if v1-v0<-.015 else 3))
                return dict(h=h,y=y,kind=kind,k=k,g=g,b=b,t=t,load=r.get('load_n',-1.),
                            damping=r.get('damping',-1.),sign=r.get('sign',0),force=force,motion=motion)
            if rec:
                assert clean[stem]==r['source_sha']
                samples.append(one(24,'recover'))
            elif drag:
                samples.append(one(0,'drag'))
            else:
                clean[stem]=r['sha256']
                t=anchors[(g+b%4+k)%len(anchors)]
                samples.append(one(t,'smooth'))
                if k<2 and t!=24: samples.append(one(24,'clean24'))
                if g==40 and b==0 and task in ('drawer','brake','eight'):
                    timeline.extend(one(i,'timeline') for i in range(80))
            if (OUT/'STOP').exists(): raise InterruptedError
        print(source,len(samples))
    # No identical histories across train and validation partitions.
    keys=[set(),set()]
    for r in samples:
        keys[int(r['g']>=40)].add(hashlib.sha256(r['h'].tobytes()).digest())
    assert not keys[0]&keys[1]
    emit('base',samples)
    emit('timeline',timeline)
    (OUT/'inputs.json').write_text(json.dumps(dict(sources={k:PIN[k] for k in ('smooth93','drag92','recovery93')},
        unique_history=[len(s) for s in keys],overlap=0),indent=2))

def forks():
    from challenge97 import probe
    from route_a.feedback92 import Simulator
    out=[]
    rows=manifest('smooth93')
    for k,task in enumerate(TASKS):
        sim=Simulator(task,render=False)
        try:
            for r in rows:
                if r['task']!=task or r['split']!='val':continue
                assert 40<=r['group']<45
                t,axis,amp,y,h=probe(r,sim)
                for i,sign in enumerate([-1,1]):
                    out.append(dict(h=h,y=y[i],k=k,g=r['group'],b=r['branch'],t=t,axis=axis,amp=amp,sign=sign))
                if (OUT/'STOP').exists(): raise InterruptedError
            print(task,len(out))
        finally: sim.close()
    assert len(out)==480
    emit('fork',out)

if __name__=='__main__':
    if sys.argv[1]=='base':build()
    elif sys.argv[1]=='fork':forks()
    else:raise ValueError
