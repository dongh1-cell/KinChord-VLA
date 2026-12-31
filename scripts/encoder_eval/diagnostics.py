"""Paired response evaluation. Aggregate only real, unpadded steps."""
import numpy as np
from scipy.special import expit
from probes import arrays, save, table, MODELS
from infer import MODES
from pack97 import TASKS

def score(y,p):
    v=y[:,:,27]>0
    c=(y[:,:,28]>0)&v
    assert np.isfinite(p).all() and p.shape==(*v.shape,16)
    out=dict(windows=len(y),steps=int(v.sum()),
        velocity=float(np.abs(p[:,:,:6]-y[:,:,6:12])[v].mean(dtype='d')),
        torque=float(np.abs(p[:,:,6:12]-y[:,:,12:18])[v].mean(dtype='d')),
        tcp_mm=float(np.linalg.norm(p[:,:,12:15]-y[:,:,24:27],axis=2)[v].mean(dtype='d')*1000))
    if c.any():
        out.update(brier=float(np.square(expit(p[:,:,15])-y[:,:,29])[c].mean(dtype='d')),
                   contact_steps=int(c.sum()))
    return out

def groups(d):
    yield 'all',np.ones(len(d['g']),bool)
    for g in range(40,45):yield 'layout'+str(g),d['g']==g
    for k,task in enumerate(TASKS):yield task,d['k']==k

def sensitivity():
    base=arrays('base')
    meta=arrays('variation_index')
    ids,twin=meta['ids'],meta['twin']
    d={k:v[ids] for k,v in base.items()}
    assert np.all(d['g']>=40)
    for field in ('k','g','t','kind'):
        np.testing.assert_array_equal(d[field],d[field][twin])
    assert np.array_equal(d['b']%4,d['b'][twin]%4)
    assert np.all(d['b']!=d['b'][twin])
    y=d['y']
    rows=[]
    natural=[]
    for m in MODELS:
        data=arrays(m+'_base')
        ref=data['pred'][ids]
        for kind in ('smooth','drag','recover'):
            ix=(base['kind']==kind)&(base['g']>=40)
            natural.append(dict(model=m,source=kind,**score(base['y'][ix],data['pred'][ix])))
        for tag in MODES:
            p=ref if tag=='normal' else arrays(m+'_'+tag)['pred']
            slices=list(groups(d))+[(kind,d['kind']==kind) for kind in ('smooth','drag')]
            for label,index in slices:
                v=y[index,:,27]>0
                change=abs(p[index]-ref[index])[v]
                current=score(y[index],p[index])
                rows.append(dict(model=m,mode=tag,group=label,**current,
                    shift_velocity=float(change[:,:6].mean()),shift_torque=float(change[:,6:12].mean())))
    table('natural',natural)
    table('sensitivity',rows)
    for r in rows:
        if r['group']=='all':print(r['model'],r['mode'],*[round(r[k],6) for k in ('velocity','torque','tcp_mm','brier')])

def counterfactual():
    full=arrays('fork')
    assert len(full['h'])==480
    for key in ('h','g','k','b','t','axis','amp'):
        np.testing.assert_array_equal(full[key][::2],full[key][1::2])
    assert (full['sign'][::2]==-1).all() and (full['sign'][1::2]==1).all()
    d={k:v[::2] for k,v in full.items()}
    assert (full['y'][:,:5,27]==1).all()
    delta=lambda x:x[1::2,:5]-x[::2,:5]
    du=delta(full['y'][:,:,:6])
    mask=np.arange(6)[None,:]==d['axis'][:,None]
    assert np.all((du!=0)==mask[:,None,:])
    assert (np.bincount(d['axis'])==40).all()
    np.testing.assert_allclose(du.sum(2),2*d['amp'][:,None]*[.25,.75,1,.75,.25],atol=1e-6)
    truth=delta(full['y'][:,:,[*range(6,18),24,25,26]])
    X={'null':np.zeros_like(truth)}
    for m in MODELS:
        a=arrays(m+'_fork')
        np.testing.assert_array_equal(a['z'][::2],a['z'][1::2])
        X[m]=delta(a['pred'][:,:,:15])
    rows=[]
    sensitivities={}
    pair_rows=[]
    idxs=list(groups(d))+[('axis'+str(j+1),d['axis']==j) for j in range(6)]
    idxs+=[('amp'+str(amp),d['amp']==amp) for amp in (.004,.008)]
    for name,x in X.items():
        err=abs(truth-x).astype('d')
        per={'tcp_mm':1000*np.linalg.norm(err[:,:,12:15],axis=2).mean(1)}
        for key,sl in [('velocity',slice(6)),('torque',slice(6,12))]:
            a=err[:,:,sl].mean(1)
            per[key]=a.mean(1)
            per[key+'_direct']=a[mask]
            per[key+'_other']=a[~mask].reshape(len(a),5).mean(1)
        for i in range(len(x)):
            pair_rows.append(dict(model=name,task=TASKS[d['k'][i]],layout=d['g'][i],branch=d['b'][i],
                                  t=d['t'][i],axis=d['axis'][i]+1,amp=d['amp'][i],
                                  **{k:float(v[i]) for k,v in per.items()}))
        for label,ix in idxs:
            rows.append(dict(model=name,group=label,pairs=int(ix.sum()),**{k:float(v[ix].mean()) for k,v in per.items()}))
            if label=='all':print(rows[-1])
    for name,x in dict(truth=truth,old=X['old'],new=X['new']).items():
        # Mean absolute gain per unit command gap, averaged over the 5-step pulse.
        for field,sl in [('velocity',slice(6)),('torque',slice(6,12))]:
            gain=abs(x[:,:,sl]).sum(1)/abs(du).sum((1,2))[:,None]
            sensitivities[name+'_'+field]=np.stack([gain[d['axis']==j].mean(0) for j in range(6)]).tolist()
    save('gain',sensitivities)
    table('counterfactual',rows)
    table('pair_errors',pair_rows)

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        {'fork':counterfactual,'sens':sensitivity}[name]()
