"""Linear readouts, fit only on training layouts. No model parameters change."""
import json
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score, r2_score, confusion_matrix

OUT=Path('outputs/encoder_eval')
MODELS=('old','new')
FEATURES=('task_time','current','command','feedback','raw','inputs','old_global','new_global','old','new')
SEED=3101

def arrays(name):
    with np.load(OUT/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def save(name,obj):
    (OUT/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def table(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)

def readout(x,a,b,y,regression):
    # Average standardized variance 1 per vector, scale Gram matrix by dimension.
    xt=x[a].astype('d')
    xv=x[b].astype('d')
    avg=xt.mean(0)
    sd=xt.std(0)
    active=sd>1e-6
    def scale(v):
        return ((v[:,active]-avg[active])/sd[active])/np.sqrt(max(1,active.sum()))
    target=y[a].astype('d') if regression else np.eye(int(y[a].max()+1))[y[a]]
    assert np.all(np.isfinite(xt)) and np.all(np.isfinite(xv))
    if not active.any(): return np.repeat(target.mean(0,keepdims=True),len(xv),axis=0)
    return Ridge(alpha=.1,solver='cholesky').fit(scale(xt),target).predict(scale(xv))

def metrics(typ,yhat,y):
    if typ=='reg':
        return dict(mae=float(abs(yhat-y).mean()),r2=float(r2_score(y,yhat)))
    pred=yhat.argmax(1)
    result=dict(acc=float(np.mean(pred==y)),
                macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)))
    if yhat.shape[1]==2:
        # A single contact task at one layout may contain positives only.
        if len(np.unique(y))==2:
            result['auc']=float(roc_auc_score(y,yhat[:,1]-yhat[:,0]))
        else:
            result['auc']=None
        result['f1']=float(f1_score(y,pred,zero_division=0))
    return result

def task_list(d,pulse):
    if pulse:
        yield 'pulse','auc',np.ones(len(d['g']),bool),d['positive']
        return
    k,g,b,t,kind=(d[a] for a in ['k','g','b','t','kind'])
    sm=kind=='smooth'
    drag=kind=='drag'
    recover=(k<2)&(t==24)&np.isin(kind,['smooth','clean24','recover'])
    for i in (0,1):
        part=recover&((g>=40)==i)
        sub=[sorted(zip(g[p],k[p],b[p])) for p in [part&(kind=='recover'),part&(kind!='recover')]]
        assert sub[0]==sub[1]
    yield 'payload','acc',sm,(b>=4).astype(int)
    yield 'load_N','reg',sm,d['load']
    yield 'heavy_N','reg',sm&(b>=4),d['load']
    # Low vs high with negative routing only; signs differ only for the high-drag twins.
    yield 'damping','acc',drag&(b<8),(b>=4).astype(int)
    yield 'coupling','acc',drag&(b>=4),(d['sign']>0).astype(int)
    yield 'contact','f1',sm&(k>=3),(d['force']>.01).astype(int)
    yield 'motion','macro_f1',sm,d['motion']
    yield 'command_offset','auc',recover,(kind=='recover').astype(int)

def features(d,name):
    from route_a.dynamics import prepare
    import jax
    import jax.numpy as j
    @jax.jit
    def engineered(h):
        mask=j.broadcast_to(h[:,:32,22:23]<=0,(len(h),32,6))
        x=prepare(j.pad(h,((0,0),(0,20),(0,0))),mask,j.ones(len(h),bool))
        a,b=np.triu_indices(6)
        return j.concatenate([x.nodes.reshape(len(h),-1),x.edges[:,:,a,b,:].reshape(len(h),-1)],1)
    h=d['h']
    n=len(h)
    flat=lambda x:x.reshape(n,-1)
    c=np.stack((d['k'],d['t']),1)
    # This shortcut check is a diagnostic only. It has no encoder features.
    context=(c[:,None]==np.unique(c,axis=0)[None]).all(-1).astype('f')
    inputs=np.concatenate([np.asarray(engineered(h[s:s+128])) for s in range(0,n,128)])
    enc={m:arrays(m+'_'+name)['z'] for m in MODELS}
    return dict(task_time=context,inputs=inputs,current=h[:,-1,:6], command=flat(h[:,:-1,6:12]),
                feedback=np.c_[flat(h[:,:,:6]),flat(h[:,:-1,12:18])],
                raw=np.c_[flat(h[:,:,:6]),flat(h[:,:-1,6:18])],
                **{m+'_global':enc[m][:,-1] for m in MODELS},
                **{m:flat(enc[m]) for m in MODELS})

def analyze(name):
    pulse=name=='pulse'
    d=arrays(name)
    x=features(d,name)
    g=d['g']
    rows=[]
    examples=[]
    detail={}
    for task,typ,mask,y in task_list(d,pulse):
        print('readout',task,flush=True)
        a=(g<40)&mask
        assert set(g[a])==set(range(40))
        masks=[(task,(g>=40)&mask)]
        if pulse:
            masks=[(task,(g>=40)&(d['t']==24)),('pulse_lag',(g>=40)&(d['t']==30))]
        for label,b in masks:
            assert set(g[b])==set(range(40,45))
            if typ!='reg':assert set(y[a])==set(y[b])
            detail[label]={}
            for tag,xv in x.items():
                pred=readout(xv,a,b,y,typ=='reg')
                scores=metrics(typ,pred,y[b])
                by_g={str(i):metrics(typ,pred[g[b]==i],y[b&(g==i)]) for i in range(40,45)}
                det=dict(by_layout=by_g)
                if typ!='reg':
                    det['confusion']=confusion_matrix(y[b],pred.argmax(1)).tolist()
                if task=='contact':
                    det['by_task']={str(k):metrics(typ,pred[d['k'][b]==k],y[b&(d['k']==k)]) for k in (3,4,5)}
                detail[label][tag]=det
                rows.append(dict(task=label,feature=tag,train=int(a.sum()),val=int(b.sum()),**scores))
                examples.extend(dict(task=label,feature=tag,index=int(ix),layout=int(g[ix]),
                                     truth=float(y[ix]),prediction=float(p if typ=='reg' else np.argmax(p)),
                                     score=float(p[1]-p[0]) if typ!='reg' and len(p)==2 else '')
                                for ix,p in zip(np.flatnonzero(b),pred))
    table(name+'_probes',rows)
    table(name+'_decisions',examples)
    save(name+'_details',detail)
    print('DONE',name)

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:analyze(name)
