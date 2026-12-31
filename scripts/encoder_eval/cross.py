"""Check cached-token replay and swap encoders while holding the response head fixed."""
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from route_a.dynamics import ResponseDecoder
from route_a.dyn_eval import restore
from pack97 import digest
from probes import arrays,table,MODELS
from infer import WEIGHTS,B

@jax.jit
def response(p,z,u,previous):
    cmd=j.concatenate([u,j.diff(u,axis=1,prepend=previous)*20],-1)
    y=ResponseDecoder().apply({'params':p},z.astype(j.bfloat16),cmd)
    return j.concatenate([y[k] for k in ('velocity','torque','xyz','contact')],-1)

def cross():
    d=arrays('fork')
    rows=[]
    mask=np.arange(6)[None,:]==d['axis'][::2,None]
    diff=lambda x:x[1::2,:5]-x[::2,:5]
    truth=diff(d['y'][:,:,[*range(6,18),24,25,26]])
    for dec in MODELS:
        path,expected=WEIGHTS[dec]
        assert digest(Path(path))==expected
        p=jax.device_put(restore(Path(path))['decoder'])
        for enc in MODELS:
            data=arrays(enc+'_fork')
            pred=[]
            for i in range(0,len(d['h']),B):
                ix=slice(i,i+B)
                pred.append(np.asarray(response(p,data['z'][ix],d['y'][ix,:,:6],d['h'][ix,-2:-1,6:12])))
            y=np.concatenate(pred)
            if enc==dec:
                print('max replay delta',enc,np.max(abs(y-data['pred'])))
                np.testing.assert_allclose(y,data['pred'],atol=1e-6,rtol=0)
            # Contact logits are outside the continuous intervention targets.
            err=np.abs(diff(y[:,:,:15])-truth)
            for g in ['all',40,41,42,43,44]:
                selected=(d['g'][::2]==g) if g!='all' else np.ones(len(mask),bool)
                stats={}
                for name,s in [('velocity',slice(6)),('torque',slice(6,12))]:
                    v=err[:,:,s].mean(1)
                    stats[name]=v[selected].mean(dtype='d')
                    stats[name+'_direct']=v[mask][selected].mean(dtype='d')
                    stats[name+'_other']=v[~mask].reshape(len(v),5)[selected].mean(dtype='d')
                stats['tcp_mm']=np.linalg.norm(err[selected,:,12:15],axis=2).mean(dtype='d')*1000
                rows.append(dict(encoder=enc,decoder=dec,group=g,**stats))
                if g=='all':print(rows[-1])
    table('cross',rows)

if __name__=='__main__':cross()
