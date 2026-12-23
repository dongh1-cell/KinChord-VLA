"""Alicia-M dynamics corpus. Rows 0..199 span [t,t+1), row 200 is terminal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from .environment import build_pick_place_xml, READY_JOINTS

KINDS = ('random','coupled','brake','payload','push','delay','precision')
PLAN = np.repeat(np.arange(7),[40,40,20,30,30,20,20])
TRI = np.triu_indices(6)
# q6, issued6, mean actuator Nm6, xyz3, grip, contact, applied6, three upper triangles
WIDTH = 92


@lru_cache(None)
def model(push):
    root = ET.fromstring(build_pick_place_xml())
    world = root.find('worldbody')
    if not push:
        world.remove(world.find("body[@name='target_cube']"))
    m = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return m,m.body_mass.copy(),m.body_inertia.copy(),m.dof_damping.copy()


def episode(seed,kind):
    r = np.random.default_rng(seed)
    push = kind == 4
    m,mass,inertia,damp = model(push)
    scale = r.uniform(1.1,1.95) if kind==3 else 1.
    lag = int(r.integers(1,5)) if kind==5 else 0
    damping = r.uniform(.65,1.65) if lag else 1.
    m.dof_damping[:6] = damp[:6]*damping
    idx = m.body('link6').id
    m.body_mass[idx] = mass[idx]*scale
    m.body_inertia[idx] = inertia[idx]*scale
    d = mj.MjData(m)
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    t = np.arange(200)[:,None]*.05
    q = READY_JOINTS+r.uniform(-.35,.35,6)
    amp = r.uniform(.08,.37,6)
    phase = r.uniform(-np.pi,np.pi,6)
    freq = r.uniform(.12,.85,6)
    if kind==1:
        freq[:] = freq[0]
        phase = phase[0]+r.choice([0,np.pi/2,np.pi],6)
    if kind==6:
        amp *= .08
    u = q+amp*np.sin(phase+2*np.pi*freq*t)
    if kind==0:
        knots = r.uniform(-1,1,(21,6))*amp
        u = q+np.stack([np.interp(t[:,0],np.arange(21)*.5,v) for v in knots.T],1)
    if kind==2:
        for k in range(10,200,25):
            u[k:k+10] = u[k]
    friction = 0.
    if push:
        friction = r.uniform(.2,1.4)
        m.geom('target_cube_geom').friction[0] = friction
        m.geom('floor').friction[0] = friction
        sign = r.choice([-1.,1.])
        q = np.array([.01267,-1.75071,-1.02855,0,-.83775,.01117])
        u = np.tile(q,(200,1))
        u[:,0] += sign*r.uniform(.24,.45)*np.sin(t[:,0]*r.uniform(1.,3.))
        u[:,5] += u[:,0]-q[0]
        d.qpos[8:11] = [.29+r.uniform(-.008,.008),sign*r.uniform(.055,.072),.02]
    u = np.clip(u,*m.actuator_ctrlrange[:6].T)
    d.qpos[:6] = u[0]
    finger = .044 if push else r.uniform(.002,.046)
    d.ctrl[6:] = d.qpos[6:8] = [-finger,finger]
    a = np.zeros((201,WIDTH),np.float32)
    p,w = np.empty((2,3,m.nv))
    mat = np.empty((m.nv,m.nv))
    site = m.site('tool0_site').id
    fingers = {m.body(n).id for n in ('link7','link8')}
    for i,row in enumerate(a):
        mj.mj_forward(m,d)
        row[:6] = d.qpos[:6]
        row[18:21] = d.site_xpos[site]
        row[21] = 1+(d.qpos[6]-d.qpos[7])*10
        mj.mj_jacSite(m,d,p,w,site)
        mj.mj_fullM(m,mat,d.qM)
        row[29:50] = (p.T@p)[TRI]
        row[50:71] = (w.T@w)[TRI]
        row[71:] = mat[TRI]
        if i==200:
            break
        row[6:12] = u[i]
        d.ctrl[:6] = row[23:29] = u[max(i-lag,0)]
        tau = np.zeros(6)
        for _ in range(25):
            mj.mj_step(m,d)
            tau += d.qfrc_actuator[:6]
            if d.ncon and not row[22]:
                for c in d.contact:
                    if m.geom_bodyid[c.geom1] in fingers or m.geom_bodyid[c.geom2] in fingers:
                        row[22] = 1
                        break
        row[12:18] = tau/25
    if (not np.isfinite(a).all() or abs(d.time-10)>.00001 or
            any(x.number for x in d.warning) or np.max(abs(np.diff(a[:,:6],axis=0)))>.75):
        raise ValueError('unstable')
    return a,[seed,kind,scale,lag,damping,friction]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shard(args):
    root,i = args
    path = root/f'{i:04}.npz'
    stamp = path.with_suffix('.json')
    if stamp.exists():
        rec = json.loads(stamp.read_text())
        if rec['sha256']!=digest(path):
            raise ValueError(path)
        return rec
    data,meta = [],[]
    for j,k in enumerate(PLAN):
        for retry in range(10):
            try:
                a,b = episode(1000000+200*i+j+retry*1000000,int(k))
                if k==4 and not a[:,22].any():
                    continue
                break
            except ValueError as ex:
                if str(ex)!='unstable':
                    raise
        else:
            raise RuntimeError((i,j))
        data.append(a)
        meta.append(b)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,data=data,meta=meta)
    tmp.replace(path)
    rec = dict(id=i,sha256=digest(path),contacts=int(np.sum(np.array(data)[:,:,22])))
    tmp.write_text(json.dumps(rec))
    tmp.replace(stamp)
    return rec


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=24)
    args = parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    assert mj.__version__=='2.3.7'
    code = digest(Path(__file__))
    stamp = args.root/'source.sha256'
    if stamp.exists() and stamp.read_text()!=code:
        raise ValueError('Use a new dataset version')
    stamp.write_text(code)
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for n,rec in enumerate(pool.map(shard,[(args.root,i) for i in range(500)])):
            print(n+1,round(time.monotonic()-start,2),rec,flush=True)
