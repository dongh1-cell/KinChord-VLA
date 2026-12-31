"""CPU-only frozen response inference. Reuse original BF16 compute and FP32 targets."""
import time
import sys
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
from route_a.dynamics import Dynamics,prepare
from route_a.dyn_eval import restore
from pack97 import digest

OUT=Path("outputs/encoder_eval")
B=32
WEIGHTS={
    'old':('pretrained/physics01/best.msgpack','a9e4f13d3d1ee7b4be8089254d55c4085829a90d45abc290aa7e11e234683883'),
    'new':('checkpoints/retain97/best.msgpack','08fc03e08132e9a9ffacc37d9003d45425dabec8c1f3cab89a1bd07687477f1b')}
MODES=['normal','shuffle','swap','no_torque','no_command','short8','no_edges','no_cross','zero_tokens']
model=Dynamics()

@jax.jit
def predict(p,h,u,previous,mode):
    mask=j.broadcast_to(h[:,:32,22:23]<=0,(len(h),32,6))
    mask=mask|((mode==5)&(j.arange(32)[None,:,None]<24))
    x=prepare(j.pad(h,((0,0),(0,20),(0,0))),mask,j.ones(len(h),bool))
    # Neutralize all command-derived channels together, or torque + sensor flag.
    channels=j.arange(x.nodes.shape[-1])
    remove=((mode==3)&((channels==7)|(channels==8)))|((mode==4)&(channels>=4)&(channels<=6))
    node=j.where(remove,0.,x.nodes)
    offdiag=~j.eye(6,dtype=bool)[None,None,:,:,None]
    edge=j.where((mode==6)|((mode==7)&offdiag),0.,x.edges)
    # Always use the recipient's ORIGINAL command sequence and boundary derivative.
    cmd=j.concatenate([u,j.diff(u,axis=1,prepend=previous)*20],-1)
    y,z=model.apply({'params':p},x._replace(nodes=node,edges=edge,commands=cmd))
    return j.concatenate([y[k] for k in ('velocity','torque','xyz','contact')],-1),z.astype(j.float32)

@jax.jit
def zero(p,h,u,previous,mode):
    from route_a.dynamics import ResponseDecoder
    cmd=j.concatenate([u,j.diff(u,axis=1,prepend=previous)*20],-1)
    z=j.zeros((len(u),7,512),dtype=j.bfloat16)
    y=ResponseDecoder().apply({'params':p['decoder']},z,cmd)
    return j.concatenate([y[k] for k in ('velocity','torque','xyz','contact')],-1),z.astype(j.float32)

def run(name,d,p,mode=0,alt=None):
    h=d['h']
    u=d['y'][:,:,:6]
    original=h[:,-2:-1,6:12].copy()
    rows=[]
    start=time.monotonic()
    for s in range(0,len(h),B):
        if (OUT/'STOP').exists(): raise InterruptedError
        ids=np.arange(s,s+B)%len(h)
        f=zero if mode==8 else predict
        y,z=jax.device_get(f(p,(h if alt is None else alt)[ids],u[ids],original[ids],j.int32(mode)))
        assert np.isfinite(y).all() and np.isfinite(z).all()
        rows.append((y,z))
        if s%(B*16)==0:print(name,s,len(h),round(time.monotonic()-start,2),flush=True)
    y,z=(np.concatenate(a)[:len(h)] for a in zip(*rows))
    tmp=OUT/(name+'.tmp.npz')
    data={'pred':y}
    if mode==0:data['z']=z
    np.savez(tmp,**data)
    tmp.replace(OUT/(name+'.npz'))
    print('DONE',name,len(h),round(time.monotonic()-start,2),flush=True)

def variations(d):
    # Equal-strength mirror comparisons for drag, matched load twins for smooth.
    ids=np.flatnonzero((d['g']>=40)&((d['kind']=='smooth')|((d['kind']=='drag')&(d['b']>=4))))
    q={k:v[ids] for k,v in d.items()}
    lookup={(s,k,g,b,t):i for i,(s,k,g,b,t) in enumerate(zip(*(q[a] for a in ('kind','k','g','b','t'))))}
    twin=np.array([lookup[s,k,g,b^4 if s=='smooth' else 12+(b%4)-b//4*4,t] for s,k,g,b,t in lookup])
    assert len(twin)==len(ids)==320 and np.array_equal(twin[twin],np.arange(len(twin))) and np.all(twin!=np.arange(len(twin)))
    rng=np.random.default_rng(3101)
    shuffled=q['h'].copy()
    for row in shuffled:
        ix=np.flatnonzero(row[:-2,22]>0)
        row[ix]=row[rng.permutation(ix)]
    assert np.array_equal(shuffled[:,-2:],q['h'][:,-2:])
    assert np.array_equal(q['h'][q['kind']=='drag',:,6:12],q['h'][twin][q['kind']=='drag',:,6:12])
    np.savez(OUT/'variation_index.npz',ids=ids,twin=twin)
    return q,{1:shuffled,2:q['h'][twin]}

def load(name):
    with np.load(OUT/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def main(stage):
    assert jax.default_backend()=='cpu'
    (OUT/'weights.json').write_text(json.dumps(WEIGHTS,indent=2))
    for modelname,(file,expected) in WEIGHTS.items():
        assert digest(Path(file))==expected
        p=jax.device_put(restore(Path(file)))
        if stage=='variations':
            q,alts=variations(load('base'))
            for i,tag in enumerate(MODES[1:],1):
                run(modelname+'_'+tag,q,p,i,alts.get(i))
        else:
            run(modelname+'_'+stage,load(stage),p)

if __name__=='__main__':
    for stage in sys.argv[1:]:main(stage)
