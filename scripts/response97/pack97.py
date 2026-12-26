"""Pack physical response supervision separately from imitation. Run at tune94 root."""
from collections import Counter
from pathlib import Path
import hashlib, json, os
import numpy as np

PIN={
    "augment96": "774b17672c8ae1c4f35c2c995f8199adb72fe6d84d35a47487efd86ff6d8ed86",
    "drag92": "c7581fd2ccedd3f196e48d0131f588c2fe7a862bfdb4a0e62fda85c2e1476b11",
    "feedback92": "3f433f56ae7fcd913d05dccdd0837d2e29fff4d09a68c130d4c1775a56048c7d",
    "recovery93": "5f746beb9e0d823e5ba9fe7d86c3661fb8282f110229e9c9b38a985862f75467",
    "smooth93": "d17c27fbbee078e58b9ccff16e3dd822e1c0b57443ab702a26166ba5b83ccef7"
}
TASKS=('eight','brake','push','drawer','wipe','insert')
ANCHORS=(0,12,24,36,48,60,72)
OUT=Path('datasets/response97')
def root(key):
    return Path('datasets/alicia_m_'+key)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(ok, reason):
    if not ok:
        raise ValueError(str(reason))
def save(path, d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def manifest(key):
    base=root(key)
    path=base/'manifest.json'
    check(digest(path)==PIN[key],key)
    obj=json.loads(path.read_bytes())
    if 'protocol' in obj:
        check(digest(base/'protocol.json')==obj['protocol'],key+' protocol')
    if 'load_index' in obj:
        check(digest(base/'loads/index.json')==obj['load_index'],key+' loads')
    return obj['episodes']

def approved():
    d=root('augment96')
    check(digest(d/'windows.json')=='2ea09a141a6fc120ac00ee739b07338d64ca3bd18aa8a89fb65b3647bc75e95d','windows')
    w=json.loads((d/'windows.json').read_bytes())
    check(w['manifest']==PIN['augment96'] and w['split']=='train','index parent')
    out={}
    for e in w['entries']:
        steps=[]
        for win in e['windows']:
            t=win['t']
            n=min(20,80-t)
            check(win['valid_steps']==n and win['mask']==[1]*n+[0]*(20-n),'mask')
            steps.append(t)
        out[e['id']]=steps
    check(len(out)==len(w['entries'])==3200 and sum(map(len,out.values()))==5760,'selection')
    return out

def labels(task,d,tau,at):
    # U, velocity, torque, post-command joint angles and tool xyz. Last three columns
    # distinguish real target, measured contact and measured positive contact.
    y=np.zeros((20,30),np.float32)
    n=min(20,len(tau)-at)
    check(0<n<=20, at)
    s=slice(at,at+n)
    y[:n,:6]=d['sent'][s,:6]
    y[n:,:6]=y[n-1,:6]
    y[:n,6:12]=20*np.diff(d['state'][at:at+n+1,:6],axis=0)
    y[:n,12:18]=tau[s]
    y[:n,18:24]=d['state'][at+1:at+n+1,:6]
    y[:n,24:27]=d['tcp'][at+1:at+n+1]
    y[:n,27]=1
    if task in ('drawer','wipe','insert'):
        y[:n,28]=1
        y[:n,29]=d['force500'][25*at:25*(at+n),0].reshape(n,25).mean(1)>.01
    return y

def write_part(key,part,rows,meta):
    h,y,idx=map(np.stack,zip(*rows))
    check(np.isfinite(h).all() and np.isfinite(y).all() and not h[:,-1,6:18].any(),'history')
    check(np.all(y[:,:,27].sum(1)==np.minimum(20,80-idx[:,3])),'pad')
    check(np.all((idx[:,1]<40)==(part=='train')) and idx[:,1].max()<=44,'layout')
    dest=OUT/(key+'-'+part+'.npz')
    with dest.with_suffix('.part').open('wb') as f:
        np.savez(f,h=h,y=y,index=idx)
    dest.with_suffix('.part').replace(dest)
    r=dict(windows=len(h),valid_steps=int(y[:,:,27].sum()),measured=int(y[:,:,28].sum()),
           positive=int(y[:,:,29].sum()),sha256=digest(dest))
    meta[dest.stem]=r
    print(dest.stem,r,flush=True)

def build():
    from route_a.joint89 import history
    from route_a.pack93 import extend_history
    from route_a.dataset93 import Windows93
    from route_a.dataset92 import catalog92
    OUT.mkdir(exist_ok=True)
    check(not (OUT/'ready.json').exists(),'already packed')
    smooth=Windows93('train',root('smooth93'),'smooth93')
    smooth.add_recovery(root('recovery93'))
    for k in ('drag92','feedback92'):
        catalog92(root(k),k=='drag92')
    windows=approved()
    seen={'train':set(),'val':set()}
    meta={}
    totals={}
    for key in ('smooth93','drag92','recovery93','augment96','feedback92'):
        warm=33 if key=='drag92' else 10
        base=root(key)
        sets={'train':[],'val':[]}
        dups=Counter()
        count=Counter()
        for i,r in enumerate(manifest(key)):
            if i%100==0 and Path('STOP').exists():
                raise SystemExit('STOP')
            part,g,b,task=r['split'],r['group'],r['branch'],r['task']
            check(0<=g<50 and part==('train' if g<40 else 'val' if g<45 else 'test'),'split')
            if part=='test':
                continue
            name=r['source_id'] if key=='recovery93' else r['id']
            times=ANCHORS
            if key in ('recovery93','augment96'):
                parent=smooth.rows[r['source_id']]
                check(parent['sha256']==r['source_sha'] and (task,g,b,part)==tuple(parent[m] for m in ('task','group','branch','split')),name)
                times=r['supervised_anchors']
                if key=='augment96':
                    check(part=='train' and r['accepted'] and r['eligible'] and windows[name]==times,name)
                    check(times==([72] if task=='drawer' else [r['peak'],r['peak']+12]),name)
                else:
                    check(times==[24,36] and r['offset36_mm']<=.5,name)
            else:
                check(r['accepted'],name)
            p=base/'episodes'/(name+'.npz')
            z=base/'loads'/p.name
            check(digest(p)==r['sha256'] and digest(z)==r['load_sha256'],name)
            count[part]+=1
            with np.load(p,allow_pickle=False) as f,np.load(z,allow_pickle=False) as a:
                check(str(a['parent'])==r['sha256'] and tuple(f['frames'])==ANCHORS,name)
                d={m:f[m] for m in ('sent','state','edges','tcp','torque500','force500') if m in f}
                tau=a['interval_nm']
                mass=a['dynamics'][...,0]
                check(len(tau)==80+warm and len(d['state'])==len(tau)+1,name)
                tr=d['torque500'].reshape(-1,25,6)
                np.testing.assert_allclose(tr.mean(1),tau,atol=3e-6,rtol=1e-5)
                peak=np.abs(tr).max(1) if key!='drag92' else None
                if 'torque_peak' in a:
                    np.testing.assert_allclose(peak,a['torque_peak'],rtol=1e-5,atol=1e-6)
                for t in times:
                    at=t+warm
                    h=extend_history(history(d,at,tau,mass),at,peak)[0]
                    y=labels(task,d,tau,at)
                    if 'contact_valid' in a:
                        n=int(y[:,27].sum())
                        np.testing.assert_array_equal(a['contact_valid'][at:at+n],y[:n,28])
                        if y[0,28]:
                            np.testing.assert_array_equal(a['contact'][at:at+n],y[:n,29])
                    # Deduplicate the actual training tensors at float32 precision.
                    sig=hashlib.sha256(h.tobytes()+y.tobytes()).digest()
                    if sig in seen[part]:
                        dups[part]+=1
                        continue
                    seen[part].add(sig)
                    idx=np.array([TASKS.index(task),g,b,t,i,0],np.int32)
                    sets[part].append((h,y,idx))
        for part,rows in sets.items():
            if rows: write_part(key,part,rows,meta)
        totals[key]=dict(episodes=dict(count),duplicates=dict(dups))
    check(not seen['val'].intersection(seen['train']),'cross-split duplicate')
    save(OUT/'ready.json',dict(inputs=PIN,parts=meta,sources=totals,pack=digest(Path(__file__))))
    print('Verified', {p:len(v) for p,v in seen.items()},totals,flush=True)

if __name__=='__main__':
    build()
