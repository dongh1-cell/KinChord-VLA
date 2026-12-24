"""Pure controller tests plus optional integration checks against published feedback92."""
import numpy as np
import pytest

from route_a.build92 import ROOT, pair_checks
from route_a.feedback92 import FeedbackExpert, TASKS, scenario
from route_a.dataset92 import Feedback92, scenes92
from route_a.dataset92 import DRAG_ROOT
from route_a.drag92 import PRE, identify, settings


def test_pair_contract_and_controller_sign():
    for task in TASKS:
        for b in range(4):
            a,light = scenario(task,3,b)
            h,heavy = scenario(task,3,b+4)
            assert a["prompt"]==h["prompt"] and light<heavy
            np.testing.assert_array_equal(a["path"],h["path"])
    start = np.zeros((3,7))
    j = np.eye(3,6)
    model = FeedbackExpert(start,np.full(6,100.),np.ones(6))
    tau = j[2]*4
    u = model.command(0,np.zeros(6),np.zeros(6),tau,j)
    np.testing.assert_allclose(u[:6],.04*j[2])
    # A contact disturbance on a second joint changes the next action.
    w = model.command(1,np.zeros(6),np.zeros(6),tau+j[1],j)
    assert w[1]>u[1] and w[2]==pytest.approx(u[2])
    np.testing.assert_array_equal(start,0)


def test_sampling_pair_order():
    scenes = scenes92("test")
    assert len(scenes)==len(set(scenes))==240
    for (t,g,b),(tt,gg,bb) in zip(scenes[::2],scenes[1::2],strict=True):
        assert (tt,gg,bb)==(t,g,b+4) and 45<=g<50
    assert not set(scenes).intersection(scenes92("val"))


def test_reject_identical_actions_or_different_initial_rgb():
    a = dict(overview=np.zeros((1,2)),wrist_d405=np.zeros((1,2)),reference=np.zeros(1),
             state=np.zeros((11,7)),sent=np.zeros((11,7)),interval_nm=np.zeros((11,6)))
    b = {k:v.copy() for k,v in a.items()}
    b["interval_nm"][9] = 1
    with pytest.raises(ValueError):
        pair_checks(a,b)
    b["sent"][10,0] = .02
    pair_checks(a,b)
    b["overview"][0] = 1
    with pytest.raises(ValueError):
        pair_checks(a,b)


@pytest.mark.skipif(not (ROOT/"manifest.json").exists(),reason="optional feedback92 data")
def test_archive_adapter_and_causality():
    from route_a.kinchord import batch
    from route_a.joint89 import attach_history,history
    from route_a.loads88 import attach
    from route_a.build9a import ANCHORS
    ds = Feedback92("train")
    schedule = ds.epoch(0)
    assert len(schedule)==len(set(schedule))==13440
    assert set(ds.rows[k]["task"] for k,_ in schedule[:6])==set(TASKS)
    assert not any(ds.rows[k]["group"]>=40 for k,_ in schedule)
    with pytest.raises(ValueError):
        ds.example("push_49_0",0)
    for task in TASKS:
        pair = []
        for b in (0,4):
            key = f"{task}_00_{b}"
            file = ROOT/"loads"/(key+".npz")
            for anchor in (0,ANCHORS[-1]):
                t = anchor+10
                item = batch(ds.example(key,anchor))
                item = attach(item,file,t,ds.rows[key]["sha256"])
                item = attach_history(item,ds,key,t,file)
                assert item.history.shape==(1,34,92)
                assert item.actions.shape==(1,20,32)
                assert not np.asarray(item.actions)[...,7:].any() and not item.motion.any()
                assert item.targets.torque_ok.sum()==6*(20 if not anchor else 8)
                if anchor==0:
                    pair.append(item)
            episode = (ds.air if task in TASKS[:3] else ds.contact).episode(key)
            assert set(episode)=={"overview","wrist_d405","frames","state","time","sent","qvel","edges"}
            with np.load(file,allow_pickle=False) as f:
                tau,mass = f["interval_nm"],f["dynamics"][...,0]
            t=46
            expected = history(episode,t,tau,mass)
            changed = {k:d.copy() for k,d in episode.items() if k in ("sent","state","edges")}
            changed["sent"][t:] = 99
            tau[t:] = 99
            mass[t+1:] = 99
            changed["state"][t+1:] = 99
            changed["edges"][t+1:] = 99
            np.testing.assert_array_equal(history(changed,t,tau,mass),expected)
        low,high = pair
        np.testing.assert_array_equal(low.obs.tokenized_prompt,high.obs.tokenized_prompt)
        for k in low.obs.images:
            np.testing.assert_array_equal(low.obs.images[k],high.obs.images[k])
        assert np.linalg.norm(low.history[0,-2,12:18]-high.history[0,-2,12:18])>.1
        assert not np.array_equal(low.actions,high.actions)


def test_dynamic_mirror_sign_and_identification():
    assert len(scenes92("test",True))==120
    a,b = [settings("eight",1,k) for k in (4,8)]
    assert a[1]==b[1] and a[2]==-b[2]
    np.testing.assert_array_equal(a[0]["path"],b[0]["path"])
    positions = np.zeros((34,7))
    positions[2:6,0] = .02
    vel = np.diff(positions[:,:6],axis=0)*20
    for sign in (1,-1):
        axis = np.array([.8,0,sign*.6,0,0,0])
        matrix = 23*np.outer(axis,axis)
        estimate = identify(positions,vel@matrix+vel*3,np.full(6,3))
        np.testing.assert_allclose(estimate,matrix,atol=1e-6)


@pytest.mark.skipif(not (DRAG_ROOT/"manifest.json").exists(),reason="optional dynamic data")
def test_dynamic_clocks_and_no_command_shortcut():
    from route_a.train88 import collate
    import json
    import jax
    ds = Feedback92("train",drag=True)
    order = ds.epoch(0)
    assert len(order)==len(set(order))==6720
    assert {ds.rows[k]["task"] for k,t in order[:2]}=={"eight","brake"}
    keys = [("eight_03_"+str(k),0) for k in (0,4,8)]
    loads = DRAG_ROOT/"loads"
    index = json.loads((loads/"index.json").read_bytes())
    item = collate(ds,keys,jax.devices()[0],(loads,index["files"]),"tiny")
    assert item.history.shape==(3,34,92)
    for i in (1,2):
        np.testing.assert_array_equal(item.obs.tokenized_prompt[0],item.obs.tokenized_prompt[i])
        for x in item.obs.images.values():
            np.testing.assert_array_equal(x[0],x[i])
        np.testing.assert_array_equal(item.history[0,:,6:12],item.history[i,:,6:12])
        np.testing.assert_array_equal(item.history[0,-1,:6],item.history[i,-1,:6])
        assert not np.array_equal(item.history[0,:,12:18],item.history[i,:,12:18])
    for i,(key,_) in enumerate(keys):
        with np.load(loads/(key+".npz")) as f:
            np.testing.assert_array_equal(item.history[i,:-1,12:18],f["interval_nm"][:PRE])
            np.testing.assert_array_equal(item.targets.torque[i],f["interval_nm"][PRE:PRE+20])
        ep = ds.air.episode(key)
        decoded = ds.air.adapter(ds.rows[key]["prompt"]).decode(item.actions[i],ep["state"][PRE])
        np.testing.assert_allclose(decoded,ep["sent"][PRE:PRE+20],atol=1e-4)


@pytest.mark.skipif(not (DRAG_ROOT/"manifest.json").exists(),reason="optional dynamic data")
def test_held_out_triples_reach_the_physics_encoder():
    """Check the actual observation and features after the training transforms."""
    import json
    import jax
    import jax.numpy as jnp
    from route_a.dynamics import prepare
    from route_a.train88 import collate

    ds = Feedback92("test",drag=True)
    root = DRAG_ROOT/"loads"
    files = json.loads((root/"index.json").read_bytes())["files"]
    scenes = scenes92("test",True)
    assert len(scenes)==120
    for offset in range(0,len(scenes),3):
        keys = [(f"{t}_{g:02}_{k}",0) for t,g,k in scenes[offset:offset+3]]
        b = collate(ds,keys,jax.devices("cpu")[0],(root,files),"tiny")
        for part in jax.tree.leaves(b.obs):
            values = np.asarray(part)
            for i in (1,2):
                np.testing.assert_array_equal(values[0],values[i],err_msg=str(keys))
        assert not np.asarray(b.motion).any()
        features = prepare(jnp.pad(b.history,((0,0),(0,20),(0,0))),
                           jnp.zeros((3,32,6),bool),jnp.ones(3,bool))
        nodes = np.asarray(features.nodes)
        for i in (1,2):
            np.testing.assert_array_equal(nodes[0,...,4],nodes[i,...,4])
        # Mirror branches must remain distinguishable after feature extraction.
        for tensor in (nodes[...,2],nodes[...,7],features.edges[...,2:4],b.actions[:,:12,:6]):
            values = np.asarray(tensor)
            assert np.isfinite(values).all() and not np.array_equal(values[1],values[2]),keys
