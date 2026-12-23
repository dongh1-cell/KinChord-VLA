"""Validate every shard before releasing an immutable manifest for training."""
from pathlib import Path
import json
import sys
import numpy as np
from .dyn_data import PLAN, KINDS, TRI, WIDTH, digest


def partition(i):
    return ('val' if i%20==18 else 'test' if i%20==19 else 'train')


def check(root,i):
    path = root/f'{i:04}.npz'
    rec = json.loads(path.with_suffix('.json').read_text())
    if rec['id']!=i or digest(path)!=rec['sha256']:
        raise ValueError(path)
    with np.load(path,allow_pickle=False) as f:
        a,m = f['data'],f['meta']
    if a.shape!=(200,201,WIDTH) or m.shape!=(200,6) or not np.isfinite(a).all() or not np.isfinite(m).all():
        raise ValueError('invalid data')
    np.testing.assert_array_equal(m[:,0]%1000000,i*200+np.arange(200))
    np.testing.assert_array_equal(m[:,1],PLAN)
    np.testing.assert_array_equal(m[:,3]>0,PLAN==5)
    idx = np.maximum(0,np.arange(200)-m[:,3:4].astype(int))
    np.testing.assert_array_equal(a[:,:200,23:29],a[np.arange(200)[:,None],idx,6:12])
    contacts = a[:,:200,22].sum(1)
    if np.any(contacts[PLAN==4]<1) or contacts.sum()!=rec['contacts']:
        raise ValueError('missing contact')
    mass = np.empty((200,201,6,6),np.float32)
    mass[:,:,TRI[0],TRI[1]] = mass[:,:,TRI[1],TRI[0]] = a[...,71:]
    np.linalg.cholesky(mass)
    for j in (29,50):
        mat = a[...,j:j+21]
        if np.any(mat[...,[0,6,11,15,18,20]]<0):
            raise ValueError('Jacobian')
    v = np.diff(a[...,:6],axis=1)*20
    if np.max(abs(v))>15.01 or np.any(np.max(abs(v),axis=(1,2))<.00001):
        raise ValueError('motion')
    return dict(**rec,split=partition(i),vmax=float(abs(v).max()),
                taumax=float(abs(a[...,12:18]).max()),retries=int((m[:,0]>=2000000).sum()))


def audit(root):
    code = digest(Path(__file__).with_name('dyn_data.py'))
    if code!=(root/'source.sha256').read_text():
        raise ValueError('generator version')
    shards = []
    for i in range(500):
        shards.append(check(root,i))
        if i%25==24:
            print('verified',i+1,flush=True)
    counts = {k:int(v)*500 for k,v in zip(KINDS,np.bincount(PLAN),strict=True)}
    result = dict(generator=code,counts=counts,steps=20000000,hz=20,sim_hz=500,
                  split={s:200*sum(x['split']==s for x in shards) for s in ('train','val','test')},
                  contacts=sum(x['contacts'] for x in shards),shards=shards)
    tmp = root/'manifest.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(root/'manifest.json')
    print({k:v for k,v in result.items() if k!='shards'})


if __name__=='__main__':
    audit(Path(sys.argv[1]))
