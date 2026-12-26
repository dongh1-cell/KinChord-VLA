"""Fixed, stratified replay from physics01. Its contact definition differs, so it is masked."""
import json
from pathlib import Path
import numpy as np
from pack97 import OUT,check,digest,save

def build():
    folder=Path('incoming')
    path=folder/'legacy.json'
    check(digest(path)=='d811e3f8347d0c398a9dd6bd2da8b9cdd4dcf7ca96789b157ff0f7ae40f3e5a4','physics01 manifest')
    stats={}
    m=json.loads(path.read_bytes())
    for split,ids in [('train',range(8)),('val',[18,38])]:
        hs,ys,ix=[],[],[]
        for i in ids:
            entry=m['shards'][i]
            p=folder/f'{i:04d}.npz'
            check(entry['id']==i and entry['split']==split and digest(p)==entry['sha256'],p)
            with np.load(p,allow_pickle=False) as f:
                rows=f['data']
                kind=f['meta'][:,1].astype(int)
            check(rows.shape==(200,201,92) and set(kind)==set(range(7)),p)
            off=np.random.default_rng(9700+i).integers(0,37,size=(200,4))
            for j in range(4):
                starts=off[:,j]+j*37
                a=rows[np.arange(200)[:,None],starts[:,None]+np.arange(54)]
                h=a[:,:34].copy()
                h[:,-1,6:18]=0
                h[:,:,18:21]=0
                h[:,:,22]=1
                h[:,:,23:29]=0
                y=np.zeros((200,20,30),np.float32)
                y[:,:,:6]=a[:,33:53,6:12]
                y[:,:,6:12]=np.diff(a[:,33:,:6],axis=1)*20
                y[:,:,12:18]=a[:,33:53,12:18]
                y[:,:,18:24]=a[:,34:,:6]
                y[:,:,24:27]=a[:,34:,18:21]
                y[:,:,27]=1
                hs.append(h)
                ys.append(y)
                ix.append(np.stack((kind,starts,np.arange(200),np.full(200,i)),axis=1))
        h,y,index=map(np.concatenate,(hs,ys,ix))
        check(np.isfinite(h).all() and np.isfinite(y).all(),split)
        target=OUT/('replay-'+split+'.npz')
        np.savez(target,h=h,y=y,index=index)
        stats[target.stem]=dict(windows=len(h),shards=list(ids),sha256=digest(target))
    print(stats,flush=True)
    save(OUT/'legacy.json',dict(parts=stats,source=digest(path),script=digest(Path(__file__))))
if __name__=='__main__':
    build()
