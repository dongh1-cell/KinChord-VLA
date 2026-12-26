"""Matched adjacent windows for training. Future events are targets, never encoder inputs."""
import json
from pathlib import Path

import numpy as np

from .build9a import ANCHORS,NORM,split
from .dataset92 import Feedback92,Deployment92,_Branch,inputs92,ROOT as ORIGINAL,DRAG_ROOT,DRAG_TASKS
from .eval9 import TASKS,W
from .feedback92 import Simulator
from .motion_data import digest
from .pack93 import extend_history,pack_future
from .teach93 import ROOT,future_labels


def directory(name):
    return {'smooth93':ROOT,'feedback92':ORIGINAL,'drag92':DRAG_ROOT}[name]


def sources(root,drag):
    return [*inputs92(root,drag),*(Path('route_a')/(n+'.py') for n in
            ('dataset93','teach93','physics93','pack93','learn93'))]


class Windows93(Feedback92):
    def __init__(self,partition,root,kind):
        self.kind=kind
        self.recovery=None
        self.manifest=root/'manifest.json'
        if kind!='smooth93':
            super().__init__(partition,root,kind=='drag92')
            return
        cfg=json.loads((root/'protocol.json').read_bytes())
        meta=json.loads((root/'manifest.json').read_bytes())
        index=root/'loads'/'index.json'
        if (cfg['version']!='smooth93-v1' or cfg['norm']!=NORM or cfg['anchors']!=list(ANCHORS)
            or cfg['warmup']!=W or cfg['branches']!=8 or digest(root/'protocol.json')!=meta['protocol']
            or digest(index)!=meta['load_index']):
            raise ValueError('Invalid smooth93 archive')
        loads=json.loads(index.read_bytes())['files']
        self.rows={r['id']:r for r in meta['episodes']}
        if len(self.rows)!=2400 or len(meta['episodes'])!=2400 or len(loads)!=2400:
            raise ValueError('Missing pairs')
        for task in TASKS:
            for g in range(50):
                for b in range(8):
                    key=f'{task}_{g:02}_{b}'
                    r=self.rows[key]
                    pair=self.rows[f'{task}_{g:02}_{b%4}']
                    if ((r['task'],r['group'],r['branch'],r['split'])!=(task,g,b,split(g))
                        or r['pair']!=pair['id'] or pair['prompt']!=r['prompt'] or not r['accepted']
                        or r['load_sha256']!=loads[key+'.npz'] or r['lam']!=pair['lam']):
                        raise ValueError(key)
        self.tasks=TASKS
        self.partition=partition
        self.warmup=W
        self.air=_Branch(root,self.rows,partition,TASKS[:3])
        self.contact=_Branch(root,self.rows,partition,TASKS[3:])

    def epoch(self,seed):
        # Pair all six adjacent combinations, including the short terminal window.
        order=[]
        for name,t in super().epoch(seed):
            if t==ANCHORS[-1]:
                continue
            if self.recovery and t==24 and name in self.recovery.rows:
                r=self.recovery.rows[name]
                # Both loads of a pair see the same intervention. Keep the total budget fixed.
                if (seed+r['group']+r['branch']%4)%2==0:
                    name='recover_'+name
            order.extend([(name,t),(name,t+12)])
        return order

    def add_recovery(self,folder):
        from copy import copy
        if self.kind!='smooth93' or self.partition!='train':
            raise ValueError('Recovery requires the smooth93 training split')
        meta=json.loads((folder/'manifest.json').read_bytes())
        if meta['version']!='recovery93-v1' or meta['parent']!=digest(self.manifest):
            raise ValueError('Recovery data parent changed')
        rows={}
        for r in meta['episodes']:
            if r['split']!='train':
                continue
            name=r['source_id']
            orig=self.rows[name]
            if (orig['split']!='train' or orig['sha256']!=r['source_sha'] or orig['prompt']!=r['prompt']
                or r['supervised_anchors']!=[24,36] or r['offset36_mm']>.5 or name in rows):
                raise ValueError(name)
            rows[name]=r
        if len(rows)!=640:
            raise ValueError('Incomplete recovery set')
        self.recovery=copy(self)
        self.recovery.rows=rows
        # Eligibility here belongs only to the two suffix windows. Keep the
        # full-episode pass/fail intact in self.recovery.rows and on disk.
        windows={k:dict(r,accepted=r['offset36_mm']<=.5) for k,r in rows.items()}
        self.recovery.air=_Branch(folder,windows,'train',('eight','brake'))
        self.recovery.contact=_Branch(folder,{},'train',())
        self.recovery_loads=(folder/'loads',{k+'.npz':r['load_sha256'] for k,r in rows.items()})

    def resolve(self,key,loads):
        name,t=key
        if not name.startswith('recover_'):
            return self,key,loads
        if not self.recovery or t not in (24,36):
            raise ValueError('Only supervise recovery after the perturbation')
        return self.recovery,(name.removeprefix('recover_'),t),self.recovery_loads if loads else None

    def labels(self,b,key,t,path):
        from .learn93 import Supervision
        r=self.rows[key]
        at=t+self.warmup
        with np.load(path,allow_pickle=False) as a:
            load={k:a[k] for k in a.files if k not in ('dynamics','parent')}
        if self.kind=='feedback92':
            with np.load(path.parent.parent/'episodes'/path.name,allow_pickle=False) as f:
                load.update(future_labels(f,r['task']))
        h=extend_history(b.history,at,load.get('torque_peak'))
        y=pack_future(load,at,r['task'],t,r['branch'])
        return b._replace(history=h,targets=Supervision(*b.targets,y[None]))


class Sensor93(Simulator):
    def start(self,s,load_n):
        self.peaks=[]
        return super().start(s,load_n)

    def step(self,u,trace=True):
        samples=super().step(u,trace)
        if trace:
            self.peaks.append(np.abs(samples[:,:6]).max(0))
        return samples


class Deployment93(Deployment92):
    def __init__(self,task,drag=False):
        if drag:
            super().__init__(task,True)
        else:
            self.task,self.drag,self.sim=task,False,Sensor93(task,render=True)

    def run(self,g,branch,policy,*,physical,visual_motion=False):
        def wrapped(t,state,image,wrist,h,x,prompt):
            if physical:
                peak=None if self.drag else np.asarray(self.sim.peaks)
                h=extend_history(h,t+(33 if self.drag else W),peak)
            return policy(t,state,image,wrist,h,x,prompt)
        return super().run(g,branch,wrapped,physical=physical,visual_motion=visual_motion)
