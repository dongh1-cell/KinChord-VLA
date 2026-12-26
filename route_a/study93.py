"""Frozen full-model interventions. Simulation only. All policy changes are opt-in."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .data import feedback_features
from .environment import action7_to_ctrl8, qpos_to_state7
from .eval9 import Episode, W, TASKS, specs, stability
from .motion_data import digest, write
from .score9 import air_score, contact_score

MODES = ('raw','servo','teacher24','short24','reset24','command','response')


def smooth(u,previous):
    # No future replan is visible. Solve on the actual executed part of this block.
    diff = np.diff(np.eye(len(u)+3), n=3, axis=0)
    a,b = diff[:,:3],diff[:,3:]
    return np.linalg.solve(np.eye(len(u))+b.T@b,u-b.T@a@previous[-3:])


def scores(candidates, h, n):
    """Same two actions/noise draws. Only the second cost reads predicted responses."""
    u = np.stack([p['actions'][:n,:6] for p in candidates])
    v,tau = [np.stack([p[k][:n] for p in candidates]) for k in ('velocity','torque')]
    q = h[0,-2:,:6]
    hist = np.broadcast_to(h[0,-4:-1,6:12],(len(u),3,6))
    prev = (q[1]-q[0])*20
    da = np.diff(v,axis=1,prepend=np.broadcast_to(prev,(len(u),1,6)))
    dtau = np.diff(tau,axis=1,prepend=np.broadcast_to(h[0,-2,12:18],(len(u),1,6)))
    change = np.diff(np.concatenate((hist,u),axis=1),n=3,axis=1)
    command = np.abs(change).mean((1,2))/.004
    response = command + np.abs(da).mean((1,2))/.04 + .25*np.abs(dtau).mean((1,2))/.15
    return np.stack([command,response],axis=-1)


def short_history(h):
    # Repeat the earliest retained state, as at a genuine cold start with ten intervals.
    x=h.copy()
    x[:,:-11]=h[:,-11:-10]
    x[:,:-11,6:12]=h[:,-11:-10,:6]
    x[:,:-11,12:18]=0
    return x


class StudyEpisode(Episode):
    def rollout(self,g,b,mode,actor,*,physical,expert=None,teacher=None):
        if mode not in MODES:
            raise ValueError(mode)
        s=specs(self.task,g,b)
        init=self.start(s)
        e=self.env
        m,d=e.model,e.data
        states,sent,tcp,tip,hits,pos,torques,masses,plans,choices,costs,pred=[],[],[],[],[],[],[],[],[],[],[],[]
        mat=np.empty((m.nv,m.nv))
        speed=np.empty(((W+80)*25,6))
        force=np.zeros(((W+80)*25,3))
        clipped=0
        for t in range(-W,81):
            e.cues(max(0,t),s['path'])
            mj.mj_forward(m,d)
            states.append(qpos_to_state7(d))
            tcp.append(d.site_xpos[e.site_id].copy())
            pos.append(d.qpos.copy())
            if self.contact:
                tip.append(d.site_xpos[e.tip].copy())
            else:
                hits.append(any(e.cube_body_id in ids and e.fingers.intersection(ids)
                     for c in d.contact for ids in [set(m.geom_bodyid[[c.geom1,c.geom2]])]))
            if t==80:
                break
            if physical:
                mj.mj_fullM(m,mat,d.qM)
                masses.append(mat[:6,:6].copy())
            if t<0:
                u=init
            elif mode=='reset24' and t<24:
                u=expert[W+t]
            else:
                if t%12==0:
                    n=min(12,80-t)
                    h=()
                    if physical:
                        from .joint89 import history
                        _,edges=feedback_features(e,states)
                        h=history(dict(state=np.array(states),sent=np.array(sent),edges=edges),
                                  len(sent),np.asarray(torques),np.asarray(masses))
                        if t==24 and mode=='short24':
                            h=short_history(h)
                        if t==24 and mode=='teacher24':
                            h=teacher.copy()
                    rgb=[self.frame(k) for k in ('overview','wrist_d405')] if self.renderer else [None,None]
                    pairs=actor(t,states[-1].copy(),*rgb,h,s['prompt'],mode in ('response','command'))
                    if any(r['actions'].shape!=(20,7) or not all(np.isfinite(v).all() for v in r.values()) for r in pairs):
                        raise ValueError('Invalid policy output')
                    ci=0
                    if len(pairs)>1:
                        cost=scores(pairs,h,n)
                        ci=int(cost[:,int(mode=='response')].argmin())
                        costs.append(cost)
                    choices.append(ci)
                    plans.append(np.stack([p['actions'] for p in pairs]))
                    if physical:
                        pred.append(np.stack([np.c_[p['velocity'],p['torque']] for p in pairs]))
                    plan=pairs[ci]['actions'][:n].copy()
                    if mode=='servo':
                        z=smooth(plan[:,:6],np.array(sent[-3:])[:,:6])
                        last=prev_z if t else sent[-1][:6]
                        plan[:,:6]=z+np.diff(z,axis=0,prepend=last[None,:])*20*m.dof_damping[:6]/m.actuator_gainprm[:6,0]
                        prev_z=z[-1].copy()
                u=plan[t%12]
            ctrl=action7_to_ctrl8(m,u)
            sent.append(np.r_[ctrl[:6],np.clip(u[6],0,1000)])
            clipped+=int(not np.array_equal(sent[-1],u))
            d.ctrl[:]=ctrl
            torque=np.empty((25,6))
            for i in range(25):
                if mode=='servo' and t>=0:
                    d.ctrl[:6]=sent[-2][:6]+(i+1)/25*(ctrl[:6]-sent[-2][:6])
                mj.mj_step(m,d)
                j=25*(t+W)+i
                speed[j]=d.qvel[:6]
                torque[i]=d.qfrc_actuator[:6]
                if self.contact:
                    force[j]=e.forces()
            torques.append(torque.mean(0))
        data=dict(state=np.array(states),sent=np.array(sent),tcp=np.array(tcp),qpos=np.array(pos),
                  tip=np.array(tip),contact=np.array(hits),force500=force,velocity500=speed,
                  reference=s['path'],goal=s['goal'],plans=np.array(plans),prediction=np.array(pred),
                  choices=np.array(choices),costs=np.array(costs),actuator_nm=np.array(torques))
        r=contact_score(s,data) if self.contact else air_score(self.task,b,data)
        r.update(mode=mode,task=self.task,group=g,branch=b,clipped=clipped,**stability(data),
                 alternate=sum(choices),decisions=len(choices))
        if self.task in ('eight','brake'):
            err=np.linalg.norm(data['tcp'][W:]-s['path'],axis=-1)*1000
            r['blocks_mm']=err[[12,24,36,48,60,72,80]].tolist()
        if physical and mode!='reset24':
            for k,y in [('velocity',np.diff(data['state'][W:,:6],axis=0)*20),('torque',data['actuator_nm'][W:])]:
                a=data['prediction'][np.arange(len(pred)),choices,:12].reshape(-1,12)[:80]
                r[k+'_mae']=float(abs((a[:,:6] if k=='velocity' else a[:,6:])-y).mean())
        return r,data


def restore(root,expected):
    import flax.nnx as nnx
    import jax
    from .kinchord import split
    from .train88 import load
    from .fair91 import FairJoint
    from .pi05_baseline import Pi05Baseline
    cfg=json.loads((root/'config.json').read_bytes())
    fair=cfg.get('fair_joint32',False)
    if not (fair or cfg.get('pi05_base')) or cfg.get('control_seven') or cfg['tiny'] or cfg['seed']!=8801:
        raise ValueError('Expected matched full weights')
    for p,sha in cfg['inputs'].items():
        if digest(Path(p))!=sha:
            raise ValueError('Source/data mismatch: '+p)
    if digest(Path('vendor/openpi/src/openpi/models/pi0.py'))!=cfg['source']['pi0.py']:
        raise ValueError('Different backbone')
    key=jax.random.key(8801)
    make=lambda k: FairJoint(k,None,False,cfg['physics']) if fair else Pi05Baseline(k)
    graph,p,fixed=split(nnx.eval_shape(make,key),'full')
    if jax.tree.leaves(fixed):
        raise ValueError('Partial checkpoint')
    shapes=jax.tree.map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype,
        sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0])),p)
    ck=root/'best.zip'
    if digest(ck)!=expected:
        raise ValueError('Unexpected evaluation weights')
    step,params=load(ck,shapes)
    assert step==33600
    @jax.jit
    def infer(params,k,obs,h):
        m=nnx.merge(graph,params,fixed)
        return m.predict(k,obs,h,None,None,steps=10)
    return cfg,fair,lambda k,obs,h:infer(params,k,obs,h)


def main(root,output,baseline,modes,limit,only=None):
    import jax
    from .six9 import Six
    from .joint89 import history
    refs=json.loads((baseline/'results.json').read_bytes())
    weights=refs[0]['weights']
    assert len(refs)==120 and all(x['weights']==weights for x in refs)
    cfg,fair,infer=restore(root,weights)
    ds=Six('val',visual_motion=False)
    key=jax.random.key(cfg['seed'])
    outputs=[]
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(weights=weights,modes=modes,limit=limit,seed=8801,sha=digest(Path(__file__)),
                  only=only,backend=jax.default_backend())
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_bytes())!=protocol:
        raise ValueError('Changed job')
    write(output/'protocol.json',protocol)
    for task in ('brake','eight','drawer','push','wipe','insert'):
        if only and task!=only:
            continue
        env=StudyEpisode(task)
        try:
            for i in range(limit):
                g,b=40+i//4,i%4
                name=f'{task}_{g}_{b}'
                for mode in modes:
                    if mode in ('short24','teacher24','reset24') and task not in ('brake','eight'):
                        continue
                    if not fair and mode not in ('raw','servo','reset24'):
                        raise ValueError(mode)
                    fn=output/(mode+'-'+name+'.json')
                    if fn.exists():
                        outputs.append(json.loads(fn.read_bytes()))
                        continue
                    teacher=expert=None
                    if mode in ('reset24','teacher24'):
                        ep=ds.air.episode(name)
                        expert=ep['sent']
                        if mode=='teacher24':
                            with np.load(Path(cfg['loads'])/(name+'.npz'),allow_pickle=False) as z:
                                assert str(z['parent'])==ds.rows[name]['sha256']
                                teacher=history(ep,W+24,z['interval_nm'],z['dynamics'][...,0])
                    def act(t,state,image,wrist,h,prompt,multi):
                        adapter=ds.air.adapter(prompt)
                        obs=adapter.observe(state,image,wrist)
                        k=jax.random.fold_in(key,(TASKS.index(task)*20+i)*100+t)
                        ys=[]
                        for kk in ((k,jax.random.fold_in(k,9301)) if multi else (k,)):
                            p={n:np.asarray(x[0]) for n,x in infer(kk,obs,h).items()}
                            p['actions']=adapter.decode(p['actions'],state)
                            ys.append(p)
                        return ys
                    row,data=env.rollout(g,b,mode,act,physical=fair,expert=expert,teacher=teacher)
                    row['id']=name
                    row['weights']=weights
                    np.savez_compressed(fn.with_suffix('.npz'),**data)
                    write(fn,row)
                    outputs.append(row)
                if i%5==4 or i+1==limit:
                    print(task,i+1,len(outputs),flush=True)
        finally:
            env.close()
    write(output/'results.json',outputs)
    print('DONE',len(outputs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','output','baseline'):
        p.add_argument(n,type=Path)
    p.add_argument('--modes',nargs='+',choices=MODES,required=True)
    p.add_argument('--limit',type=int,default=20,choices=range(1,21))
    p.add_argument('--only',choices=TASKS)
    main(**vars(p.parse_args()))
