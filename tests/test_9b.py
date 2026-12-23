import jax
import jax.numpy as jnp
import numpy as np
import pytest

from route_a.compare87 import METHODS, PRIMARY, paired
from route_a.eval9 import TASKS, scenes, trajectory_id
from route_a.contact9 import scenario
from route_a.dataset9a import Pilot9, schedule
from route_a.motion_data import digest
from route_a.build9a import split
from route_a.pilot import save, load
from route_a.train87 import optimizer, update, SEEDS


def test_side_episode_reads_verified_snapshots(tmp_path,monkeypatch):
    main = tmp_path/"push_00_0.npz"
    side = tmp_path/"side"/main.name
    side.parent.mkdir()
    fields = ("frames","state","sent","qvel","edges","time","wrist_d405")
    np.savez_compressed(main,**{name:np.array([i]) for i,name in enumerate(fields)})
    np.savez_compressed(side,overview=[11],previous=[12])
    ds = Pilot9.__new__(Pilot9)
    ds.partition,ds.root = "train",tmp_path
    ds.rows = {main.stem:dict(split="train",accepted=True,sha256=digest(main))}
    ds.side = {main.stem:digest(side)}
    opened = []
    original = type(main).open
    def count(path,*args,**kwargs):
        opened.append(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(type(main),"open",count)
    data = ds.episode(main.stem)
    assert opened==[main,side]
    assert data["overview"][0]==11 and data["previous"][0]==12
    ds.episode.cache_clear()
    side.write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):
        ds.episode(main.stem)


def test_six_plan():
    rows = {trajectory_id(t,g,b):dict(task=t,split=split(g),accepted=True)
            for t in TASKS for g in range(50) for b in range(4)}
    for seed in SEEDS:
        keys = schedule(rows,"train",seed,TASKS)
        assert len(keys)==len(set(keys))==6720
        assert keys==schedule(rows,"train",seed,TASKS)
        for i in range(0,len(keys),6):
            assert {rows[k]["task"] for k,t in keys[i:i+6]}==set(TASKS)
    for task in ("drawer","wipe","insert"):
        specs = [scenario(task,0,b) for b in range(4)]
        assert all(s["path"].shape==(81,3) for s in specs)
        assert specs[0]["physics"]!=specs[2]["physics"]


def test_optimizer_restart(tmp_path):
    tx = optimizer()
    p = dict(gate=jnp.zeros(8),motion=dict(w=jnp.ones(2)))
    state = p,tx.init(p)
    step = jax.jit(lambda state,grads:update(tx,state,grads))
    grads = [jax.tree.map(jnp.ones_like,p)]*6
    state,norm = step(state,grads)
    assert norm["gate"]>0
    assert jnp.allclose(state[0]["gate"],-1e-4,atol=1e-7)
    path = tmp_path/"resume.npz"
    save(path,1,state)
    n,restored = load(path,state)
    assert n==1
    for a,b in zip(jax.tree.leaves(step(state,grads)),jax.tree.leaves(step(restored,grads)),strict=True):
        np.testing.assert_array_equal(a,b)


def test_group_resampling():
    rows = []
    for m in METHODS:
        for seed in SEEDS:
            for task,g,b in scenes():
                rows.append(dict(id=trajectory_id(task,g,b),method=m,seed=seed,task=task,
                                 group=g,branch=b,success=m!="M1",feedback_boundary=0,
                                 command_boundary=0,jerk40_boundary=0,clipped=0,**{PRIMARY[task]:0}))
    summary = paired(rows)
    assert summary["rollouts"]==1080
    assert summary["groups"]["all"]["mean_minus_M1"]["layout_ci95"]==[1,1]
    with pytest.raises(ValueError):
        paired(rows[:-1])
    with pytest.raises(ValueError):
        paired(rows+[rows[0]])
