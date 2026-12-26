"""Create local physics-only batches, independently verifying frame/response alignment."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from .build9a import ANCHORS, split
from .motion_data import digest,write
from .teach93 import ROOT, WARM, anchors

DRAG=Path('datasets/alicia_m_drag92')
OUT=Path('outputs/study93')


def extend_history(h,at,peak=None):
    # Slots 18 and 22 denote peak availability and real states. Last row has no interval.
    x=h.copy()
    idx=np.arange(at-33,at+1)
    x[:,:,22]=idx>=0
    if peak is not None:
        past=idx[:-1]>=0
        x[:,np.flatnonzero(past),18]=1.
        x[:,np.flatnonzero(past),23:29]=peak[idx[:-1][past]]
    return x


def pack_future(load,at,task,t,branch):
    n=min(20,len(load['interval_nm'])-at)
    valid=np.arange(20)<n
    data=np.zeros((20,4),np.float32)
    if 'contact_valid' in load:
        data[:n,0]=load['contact'][at:at+n]
        data[:n,1]=load['contact_valid'][at:at+n]
    times=np.arange(t+1,t+21)
    data[:,2]=valid & np.isin(times,(*anchors(task,branch),80))
    if task=='brake':
        duration=15 if branch%4>=2 else 20
        data[:,3]=valid & (((times>=duration+2)&(times<=40)) | (times>=duration+42))
    return data


def record(root,r,warm):
    from .joint89 import history
    file=r['id']+'.npz'
    p,z=root/'episodes'/file,root/'loads'/file
    if digest(p)!=r['sha256'] or digest(z)!=r['load_sha256'] or split(r['group'])!=r['split']:
        raise ValueError('Changed episode '+file)
    with np.load(p,allow_pickle=False) as f, np.load(z,allow_pickle=False) as load:
        assert str(load['parent'])==r['sha256'] and np.array_equal(f['frames'],ANCHORS)
        d={k:f[k] for k in ('state','sent','edges')}
        tau,mass=load['interval_nm'],load['dynamics'][...,0]
        np.testing.assert_allclose(f['torque500'].reshape(-1,25,6).mean(1),tau,atol=3e-6,rtol=1e-5)
        peak=load['torque_peak'] if 'torque_peak' in load else None
        if peak is not None:
            np.testing.assert_allclose(np.max(np.abs(f['torque500'].reshape(-1,25,6)),1),peak)
            np.testing.assert_array_equal(load['contact'],f['force500'][:,0].reshape(-1,25).mean(1)>.01)
        for t in ANCHORS:
            at=warm+t
            n=min(20,80-t)
            h=extend_history(history(d,at,tau,mass),at,peak)[0]
            y=np.zeros((20,23),np.float32)
            y[:n,:6]=d['sent'][at:at+n,:6]
            y[:n,6:12]=np.diff(d['state'][at:at+n+1,:6],axis=0)*20
            y[:n,12:18]=tau[at:at+n]
            y[:,18:22]=pack_future(load,at,r['task'],t,r['branch'])
            y[:n,22]=1
            y[n:,:6]=y[n-1,:6]
            yield h,y


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    meta={}
    for root,warm,tag in ((ROOT,WARM,'smooth'),(DRAG,33,'drag')):
        rows=json.loads((root/'manifest.json').read_bytes())['episodes']
        splits=Counter(r['split'] for r in rows)
        stat={'splits':dict(splits),'parent':digest(root/'manifest.json')}
        if tag=='smooth':
            stat['weights']=dict(Counter(str(r['lam']) for r in rows))
            stat['quality']={}
            for part in ('train','val','test'):
                ss=[r for r in rows if r['split']==part]
                stat['quality'][part]={k:{j:float(np.mean([r[k][j] for r in ss])) for j in ('rms','boundary','p95')}
                    for k in ('before','after','feedback_before','feedback_after')}
                stat['quality'][part]['max_tcp_change_mm']=max(r['max_tcp_change_mm'] for r in ss)
        for part in ('train','val','test'):
            n=splits[part]*7
            h=np.empty((n,34,92),np.float32)
            y=np.empty((n,20,23),np.float32)
            i=0
            for r in rows:
                if r['split']==part:
                    for history,labels in record(root,r,warm):
                        h[i],y[i]=history,labels
                        i+=1
            assert i==n and np.isfinite(h).all() and np.isfinite(y).all()
            if part!='test':
                np.savez(out/(tag+'-'+part+'.npz'),history=h,labels=y)
            print(tag,part,n,flush=True)
        meta[tag]=stat
    write(out/'data.json',meta)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(**vars(p.parse_args()))
