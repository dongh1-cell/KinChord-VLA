"""Smooth whole demonstrations, then simulate and render again before forming windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .build92 import ROOT as PARENT, TASK_ORDER, protocol, pair_checks, save
from .feedback92 import Simulator, WARM, N
from .motion_data import digest, write

ROOT = Path("datasets/alicia_m_smooth93")
LAMBDAS = (3., .5, .06, 0.)


def anchors(task, branch):
    # One-based sample times of physical events. Preserving endpoints avoids slow release.
    d = 15 if branch % 4 >= 2 else 20
    return {'brake': (d, 40, d+40), 'eight': (64,) if d == 15 else (),
            'push': (24, 64, 68), 'drawer': (12, 20, 63, 68, 74),
            'wipe': (10, 26, 32, 48, 54, 70), 'insert': (18, 30, 44, 73 if d == 15 else 63)}[task]


@lru_cache(None)
def operator(events, lam):
    # Fixed three preceding commands and final joint position. Penalize third differences.
    diff = np.diff(np.eye(N+3), n=3, axis=0)
    w = np.ones(N)
    if events:
        w[np.asarray(events)-1] = 12.
    a, b = diff[:, 3:-1], diff[:, [0,1,2,-1]]
    mat = np.diag(w[:-1]) + lam * a.T @ a
    return np.linalg.solve(mat, np.c_[np.diag(w[:-1]), -lam*a.T@b])


def project(sent, task, branch, lam):
    u = sent[WARM:].copy()
    assert u.shape == (80,7)
    if lam:
        rhs = np.vstack((u[:-1,:6],sent[WARM-3:WARM,:6],u[-1:,:6]))
        u[:-1,:6] = operator(anchors(task,branch),lam) @ rhs
    return u


def quality(a):
    d = np.linalg.norm(np.diff(a[:,:6],n=3,axis=0),axis=-1)/.05**3
    return dict(rms=float(np.sqrt(np.mean(d*d))), p95=float(np.percentile(d,95)),
                boundary=float(np.median(d[np.arange(3,len(a))%12<3])))


def future_labels(d, task):
    # Training targets only. No contact label for push: it lacks an interval force sensor.
    c = d['force500'].reshape(-1,25,3)[:,:,0]
    measured = task in ('drawer','wipe','insert')
    return dict(contact=(c.mean(1)>.01).astype('f'), contact_valid=np.full(len(c),measured),
                torque_peak=np.max(np.abs(d['torque500'].reshape(-1,25,6)),axis=1))


def pair(engine, root, rows):
    receipt = root/'pairs'/(rows[0]['id']+'.json')
    if receipt.is_file():
        obj = json.loads(receipt.read_bytes())
        for row in obj['episodes']:
            for sub,key in [('episodes','sha256'),('loads','load_sha256')]:
                if digest(root/sub/(row['id']+'.npz')) != row[key]:
                    raise ValueError(row['id'])
        return obj
    src = []
    for row in rows:
        p = PARENT/'episodes'/(row['id']+'.npz')
        if digest(p)!=row['sha256']:
            raise ValueError(p)
        with np.load(p,allow_pickle=False) as f:
            src.append((f['sent'],f['state'],f['tcp']))
    task = rows[0]['task']
    for lam in LAMBDAS:
        trials = []
        for row,(u,q,tcp) in zip(rows,src,strict=True):
            cmd = project(u,task,row['branch'],lam)
            data,score = engine.run(row['group'],row['branch'],mode='replay',replay=cmd)
            dr = float(np.max(np.linalg.norm(data['tcp']-tcp,axis=1))*1000)
            if not score['success'] or dr>2.5:
                break
            if not all(np.isfinite(a).all() for a in data.values()):
                raise ValueError('Nonfinite sample')
            np.testing.assert_array_equal(cmd,data['sent'][WARM:])
            rec = dict(row,metrics=score,accepted=True,parent_sha256=row['sha256'],
                       max_tcp_change_mm=dr,lam=lam,
                       before=quality(u[WARM:]),after=quality(cmd),
                       feedback_before=quality(q[WARM+1:]),feedback_after=quality(data['state'][WARM+1:]))
            trials.append((rec,data))
        if len(trials)==2:
            break
    if len(trials)!=2:
        raise ValueError('No verified pair: '+rows[0]['id'])
    checks = pair_checks(trials[0][1],trials[1][1])
    for rec,d in trials:
        name = rec['id']+'.npz'
        loads = future_labels(d,task)
        for k in ('interval_nm','dynamics'):
            loads[k] = d.pop(k).astype('f')
        rec['sha256'] = save(root/'episodes'/name,d)
        loads['parent'] = np.array(rec['sha256'])
        rec['load_sha256'] = save(root/'loads'/name,loads)
    obj = dict(id=rows[0]['id'],episodes=[t[0] for t in trials],checks=checks)
    write(receipt,obj)
    return obj


def worker(job):
    root,task,pairs = job
    sim = Simulator(task,render=True)
    try:
        result = []
        for i,rows in enumerate(pairs):
            result.extend(pair(sim,root,rows)['episodes'])
            if i%20==19:
                print(task,rows[0]['group'],i+1,flush=True)
        return result
    finally:
        sim.close()


def build(root,workers=6):
    meta = protocol()
    parent = PARENT/'manifest.json'
    meta.update(version='smooth93-v1',parent=digest(parent),lambdas=list(LAMBDAS),
                generator=digest(Path(__file__)),tcp_limit_mm=2.5)
    catalog = json.loads(parent.read_bytes())
    if digest(PARENT/'protocol.json')!=catalog['protocol']:
        raise ValueError('Parent changed')
    table = {r['id']:r for r in catalog['episodes']}
    lock = root/'protocol.json'
    root.mkdir(exist_ok=True,parents=True)
    if lock.exists():
        if meta!=json.loads(lock.read_bytes()):
            raise ValueError('Use a fresh version directory')
    elif any(root.iterdir()):
        raise ValueError('Unexpected files in output')
    else:
        write(lock,meta)
    for n in ('episodes','pairs','loads'):
        (root/n).mkdir(exist_ok=True)
    jobs = []
    for start in range(0,50,5):
        for task in TASK_ORDER:
            pairs = [[table[f'{task}_{g:02}_{b+i}'] for i in (0,4)]
                     for g in range(start,start+5) for b in range(4)]
            jobs.append((root,task,pairs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(worker,jobs) for r in part]
    rows.sort(key=lambda r:r['id'])
    assert len(rows)==2400 and set(table)=={r['id'] for r in rows} and all(r['accepted'] for r in rows)
    index = root/'loads'/'index.json'
    write(index,dict(version='actuator_mean_500hz_v1',files={r['id']+'.npz':r['load_sha256'] for r in rows}))
    write(root/'manifest.json',dict(protocol=digest(lock),load_index=digest(index),episodes=rows))
    print('DONE',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=6)
    build(**vars(p.parse_args()))
