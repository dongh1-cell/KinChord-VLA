"""Larger offset demonstrations, with original whole-episode scoring, train only."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from collections import Counter
import sys,time,subprocess,json
import numpy as np
import route_a
route_a.__path__.append(str(Path('generator96/route_a').resolve()))
from generator96.augment96 import base,audit
from pack97 import PIN,digest,save,check
OUT=Path('datasets/alicia_m_wide97')
TARGET={'brake':{48:16},'eight':{36:16,48:20}}
def part(job):
    task,group,rows=job
    path=OUT/'shards'/f'{task}_{group:02}.json'
    if (OUT/'STOP').exists() or Path('STOP').exists():
        raise RuntimeError('STOP')
    if path.exists():
        return json.loads(path.read_bytes())
    sim=base.Simulator(task,render=True)
    replay=base.Simulator(task,render=False)
    records=[]
    try:
        for pair in rows:
            clean=[base.read_arrays(base.SOURCE/'episodes'/(r['id']+'.npz'),r['sha256']) for r in pair]
            for peak,size in TARGET[task].items():
                par=base.offset(sim,clean[0],pair[0],peak)
                par['delta_rad']=(np.array(par['delta_rad'])*size/par['target_mm']).tolist()
                par['target_mm']=float(size)
                batch=[]
                for sign in (-1,1):
                    grp=[base.sample(sim,d,r,par,peak,sign) for r,d in zip(pair,clean,strict=True)]
                    base.pair_checks(grp[0][1],grp[1][1])
                    batch.extend(grp)
                keep=all(r['eligible'] for r,d in batch)
                for j,(r,d) in enumerate(batch):
                    for k in ('id','quartet','pair'):
                        r[k]='wide_'+r[k]
                    r['supervised_anchors']=[peak,peak+12] if keep else []
                    r['max_change_rad']=float(np.max(abs(np.diff(d['sent'][10:,:6],axis=0))))
                    base.store(OUT,r,d)
                    audit.verify(OUT,r,replay,pair[j%2],clean[j%2],par,r['sign'],peak)
                    records.append(r)
        save(path,records)
        return records
    finally:
        sim.close()
        replay.close()
def build():
    check(not (OUT/'audit.json').exists(),'previous result')
    check(digest(base.SOURCE/'manifest.json')==PIN['smooth93'],'source')
    for folder in ('episodes','loads','shards'):
        (OUT/folder).mkdir(exist_ok=True,parents=True)
    cfg=dict(split='train',version='wide97-v1',generator=digest(Path(__file__)),base=digest(Path(base.__file__)),
             verify=digest(Path(audit.__file__)),parent=PIN['smooth93'],size_mm=TARGET,protocol=base.protocol())
    p=OUT/'protocol.json'
    if p.exists():
        check(json.loads(p.read_bytes())==json.loads(json.dumps(cfg)),'changed inputs')
    else:save(p,cfg)
    src=base.source_table(base.SOURCE)
    jobs=[(task,g,[base.parents(src,task,g,b) for b in range(4)]) for g in range(40) for task in TARGET]
    rows=[]
    with ProcessPoolExecutor(6,mp_context=get_context('spawn')) as pool:
        for j,block in enumerate(pool.map(part,jobs)):
            rows.extend(block)
            if (j+1)%8==0:print(j+1,'/80',len(rows),flush=True)
    check(len({r['id'] for r in rows})==len(rows)==1920,'coverage')
    check(all(n==4 for n in Counter(r['quartet'] for r in rows).values()),'quartets')
    entries=[]
    for r in rows:
        check(r['split']=='train' and r['group']<40,'training only')
        for folder,key in [('episodes','sha256'),('loads','load_sha256')]:
            check(digest(OUT/folder/(r['id']+'.npz'))==r[key],r['id'])
        approved=audit.windows(r)
        if approved:
            entries.append(dict(id=r['id'],source_id=r['source_id'],task=r['task'],windows=[
                dict(t=t,valid_steps=20,mask=[1]*20) for _,t in approved]))
    save(OUT/'manifest.json',dict(protocol=digest(p),episodes=rows))
    save(OUT/'windows.json',dict(manifest=digest(OUT/'manifest.json'),split='train',entries=entries))
    strata={}
    for task in TARGET:
        for t in TARGET[task]:
            block=[r for r in rows if r['task']==task and r['peak']==t]
            strata[task+str(t)]=dict(n=len(block),expert_pass=sum(r['accepted'] for r in block),
                retained=sum(bool(r['supervised_anchors']) for r in block),
                median_mm=float(np.median([r['offset_mm'] for r in block])),worst_tail_mm=max(r['max_tail_mm'] for r in block))
    result=dict(candidates=len(rows),retained=len(entries),windows=len(entries)*2,strata=strata,
                manifest=digest(OUT/'manifest.json'),window_index=digest(OUT/'windows.json'))
    save(OUT/'audit.json',result)
    print(result,flush=True)
if __name__=='__main__':
    if '--build' in sys.argv:
        build()
    else:
        import guard97
        from generator96.guard96 import resource_check
        guard97.acquire()
        p=subprocess.Popen([sys.executable,'-Bu',__file__,'--build'],start_new_session=True)
        while p.poll() is None:
            time.sleep(4)
            if p.poll() is not None: break
            try:
                reason=resource_check(p.pid)
            except Exception:
                reason='guard'
            if reason or Path('STOP').exists():
                print('yield',reason)
                (OUT/'STOP').touch()
                break
        sys.exit(p.wait())
