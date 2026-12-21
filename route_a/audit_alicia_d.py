"""Cross-check every model window with the public Parquet rows and report diagnostics."""
import hashlib
import json
from types import SimpleNamespace

import mujoco
import numpy as np

from .alicia_d import AliciaD, DEFAULT, PRE, XML, episode, read_source, require, rig, save, sha, stats
from .data import feedback_features


def check_windows(ds, record, offset, q, u):
    d = episode(ds.root,record["id"])
    ids = np.arange(0,2*len(q),3)//2
    require(len(ids)==record["anchors"]+PRE+1,"length")
    np.testing.assert_array_equal(d["source_frame"],ids)
    state, sent = q[ids], u[ids[:-1]]
    np.testing.assert_array_equal(d["state"],state)
    np.testing.assert_array_equal(d["sent"],sent)
    np.testing.assert_allclose(d["time"],ids/30.)
    dt = np.diff(ids)[:,None]/30.
    speed = np.diff(state[:,:6],axis=0)/dt
    age = (np.arange(len(ids))%2)/60.
    np.testing.assert_allclose(d["age"],age,atol=1e-12)
    np.testing.assert_allclose(d["qvel"][1:],speed)
    g = d["edges"]
    require(np.isfinite(g).all() and np.array_equal(g,g.swapaxes(1,2)),"edges")
    outer = speed[:,:,None]*speed[:,None,:]
    np.testing.assert_allclose(g[1:,:,:,2:],g[1:,:,:,:2]*outer[...,None],rtol=2e-6,atol=1e-6)
    rows = [ds.raw(j) for j in range(offset,offset+record["anchors"])]
    anchors = np.arange(PRE,len(sent))
    hist = anchors[:,None]+np.arange(-7,1)
    x,e,grip,past = [np.stack(a) for a in zip(*(r[0] for r in rows))]
    require(past.all() and np.array_equal(e,g[hist]),"history")
    prev = sent[hist-1]
    joint = state[hist,:6]
    nodes = np.stack([np.sin(joint),np.cos(joint),speed[hist-1],prev[:,:,:6]-joint,
                      prev[:,:,:6]-sent[hist-2,:6],np.broadcast_to(age[hist,None],joint.shape)],axis=-1)
    np.testing.assert_allclose(x,nodes,rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(grip,np.stack([state[hist,6],prev[:,:,6]],axis=-1)/1000)
    a,y,valid = [np.stack([r[i] for r in rows]) for i in (1,2,3)]
    future = anchors[:,None]+np.arange(20)
    np.testing.assert_array_equal(valid,future<len(sent))
    require(not y[~valid].any() and not a[~valid].any(),"padding")
    np.testing.assert_allclose(y[valid],speed[future[valid]],atol=1e-6)
    decoded = a.astype(float)
    decoded[:,:,:6] += state[anchors,None,:6]
    np.testing.assert_allclose(decoded[valid],sent[future[valid]],atol=1e-6)
    return state[anchors],a[valid]


def audit():
    report = json.loads((DEFAULT/"verified_files.json").read_bytes())
    require(report["manifest_sha256"]==sha(DEFAULT/"manifest.json"),"changed manifest")
    primary = rig()
    other = mujoco.MjModel.from_xml_path(str(XML).replace("100mm","50mm"))
    alt = SimpleNamespace(model=other,site_id=other.site("tool0_site").id)
    max_diff = np.zeros(4)
    states, actions, all_q, all_u, lag, lengths = [],[],[],[],[],[]
    seen = set()
    for split, ids in [("train",range(450)),("validation",range(450,501))]:
        ds = AliciaD(split)
        offset = count = 0
        for i,record in zip(ids,ds.episodes,strict=True):
            require(int(record["id"])==i,"split")
            _,q,u = read_source(i)
            fingerprint = hashlib.sha256(q.tobytes()+u.tobytes()).hexdigest()
            require(fingerprint==record["source_sha256"] and fingerprint not in seen,"source")
            seen.add(fingerprint)
            s,a = check_windows(ds,record,offset,q,u)
            if split=="train":
                states.append(s)
                actions.append(a)
            offset += len(s)
            count += len(a)
            all_q.append(q)
            all_u.append(u)
            lengths.append(len(q))
            lag.append([np.abs(q[j:j+len(q)-8,:6]-u[:-8,:6]).mean() for j in range(9)])
            d = episode(ds.root,record["id"])
            _,edge = feedback_features(alt,d["state"],timestamps=d["time"])
            max_diff = np.maximum(max_diff,np.abs(edge-d["edges"]).max(axis=(0,1,2)))
            if i%100==0:
                print(i,offset,flush=True)
        require(offset==len(ds),"windows")
        report[split] = dict(episodes=len(ids),windows=offset,valid_steps=count,full=offset-19*len(ids))
    require(ds.stats==stats(states,actions),"training statistics")
    q,u = np.concatenate(all_q),np.concatenate(all_u)
    lo,hi = primary.model.jnt_range[:6].T
    for k,x in [("observation",q),("target",u)]:
        report[k] = dict(min_deg_grip=np.round(np.r_[np.rad2deg(x[:,:6].min(0)),x[:,6].min()],5).tolist(),
                         max_deg_grip=np.round(np.r_[np.rad2deg(x[:,:6].max(0)),x[:,6].max()],5).tolist(),
                         out_of_range=((x[:,:6]<lo)|(x[:,:6]>hi)).sum(0).tolist())
    report.update(frames=len(q),length_range=[min(lengths),max(lengths)],
                  max_edge_difference_50mm=max_diff.tolist(),
                  lag_mae_deg_episode_mean=np.rad2deg(np.mean(lag,axis=0)).tolist(),
                  best_lag_histogram=np.bincount(np.argmin(lag,axis=1),minlength=9).tolist(),
                  aligned_mae_deg=np.rad2deg(np.abs(q[:,:6]-u[:,:6]).mean(0)).tolist())
    save(DEFAULT/"audit.json",report)
    print(report)


if __name__=="__main__":
    audit()
