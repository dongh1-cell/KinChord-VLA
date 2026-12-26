"""P0/P1 checks. Large datasets and the trained 93 adapter are optional."""
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from route_a.dataset93 import Windows93
from route_a.eval9 import Episode
from route_a.learn93 import fk,shape_terms,penalty,clean_estimate
from route_a.pack93 import extend_history
from route_a.physics93 import observations,Physical93
from route_a.study93 import short_history, smooth
from route_a.teach93 import project,ROOT


def test_report_requires_a_complete_matched_cohort():
    from route_a.report93 import select
    rows = [dict(task='brake', mode='raw', group=g, branch=b, weights='a',
                 success=b == 0, blocks_mm=[g, b], feedback_boundary=1.,
                 command_boundary=2., jerk40_boundary=3., arrival_mm=4.)
            for g in range(40, 45) for b in range(4)]
    result = select(rows, 'raw', ['brake'], 'a')
    assert result['success'] == 5 and result['blocks_mm'] == [42, 1.5]
    for bad in [rows[:-1], rows[:-1] + rows[:1], rows[:-1] + [dict(rows[-1], weights='b')]]:
        with pytest.raises(ValueError):
            select(bad, 'raw', ['brake'], 'a')


def test_fk_and_jacobian():
    import mujoco as mj
    env=Episode('brake',render=False)
    try:
        m,d=env.env.model,env.env.data
        for q in (np.zeros(6),np.array([.2,-1.,-1.1,.3,-.6,.2])):
            d.qpos[:6]=q
            mj.mj_forward(m,d)
            jac=np.zeros((3,m.nv))
            mj.mj_jacSite(m,d,jac,None,env.env.site_id)
            np.testing.assert_allclose(fk(j.array(q)),d.site_xpos[env.env.site_id],atol=2.e-6)
            np.testing.assert_allclose(jax.jacobian(fk)(j.array(q)),jac[:,:6],atol=2.e-6)
    finally:
        env.close()


def test_project_keeps_gripper_goal_and_causal_boundary():
    u=np.random.default_rng(2).normal(size=(90,7))
    a=project(u,'brake',1,3.)
    np.testing.assert_array_equal(a[:,6],u[10:,6])
    np.testing.assert_array_equal(a[-1],u[-1])
    assert np.linalg.norm(np.diff(a[:,:6],n=3,axis=0))<np.linalg.norm(np.diff(u[10:,:6],n=3,axis=0))
    q=np.arange(18).reshape(3,6)
    r=smooth(np.ones((12,6)),q)
    assert r.shape==(12,6)
    h=np.random.default_rng(3).normal(size=(1,34,92))
    short=short_history(h)
    np.testing.assert_array_equal(short[:,-11:],h[:,-11:])
    assert np.all(short[:,:-11,12:18]==0)


def test_validity_and_no_future_leak():
    h=np.zeros((1,34,92),'f')
    peak=np.ones((40,6))
    x=extend_history(h,10,peak)
    peak[10:]=200.
    np.testing.assert_array_equal(x,extend_history(h,10,peak))
    assert x[0,:,22].sum()==11 and x[0,:,18].sum()==10
    assert not x[0,-1,23:29].any()
    node,edge,mask=observations(j.array(x))
    assert int(mask.sum())==9 and not np.any(edge[:,:23]) and not np.any(node[:,:23])
    model=Physical93()
    u=j.zeros((1,20,6))
    params=model.init(jax.random.key(7),x,u)
    z,p=model.apply(params,x,u)
    zz,pp=model.apply(params,x,u.at[:,8:].set(.1))
    np.testing.assert_array_equal(z,zz)
    for k in p:
        np.testing.assert_array_equal(p[k][:,:8],pp[k][:,:8])


def test_loss_uses_actual_history_valid_overlap_and_finite_gradient():
    y=j.zeros((2,20,6))
    h=j.zeros((2,34,92))
    valid=j.arange(20)<j.array([[20],[8]])
    phase=j.ones((2,20,4))
    def terms(x,history=h):
        return shape_terms(x,y,history,valid,phase,j.zeros(2),True)
    assert float(penalty(terms(y)))==0.
    assert float(penalty(terms(y.at[1,8:].set(1.))))==0.
    changed=terms(y,h.at[:,-2,6:12].set(.03))
    assert changed['seam']==0 and changed['boundary']>0
    x=y.at[0,13,0].set(.04)
    assert terms(x)['overlap']>0
    g=jax.grad(lambda a:penalty(terms(a)))(x)
    assert np.isfinite(g).all() and g[0,13,0]>0 and not g[1,8:].any()


def test_flow_inversion_with_exact_velocity():
    class Base:
        action_out_proj=staticmethod(lambda x:x)
    k=jax.random.key(10)
    a=j.ones((2,20,32))
    eps=jax.random.normal(jax.random.split(k,3)[1],a.shape)
    clean=clean_estimate(Base(),k,a,eps-a,j.array([.2,.88]))
    np.testing.assert_allclose(a,clean,atol=5e-7)


@pytest.mark.skipif(not (ROOT/'manifest.json').exists(),reason='optional local data')
def test_adjacent_windows_and_labels():
    from route_a.train88 import collate
    from route_a.recovery93 import ROOT as recovery
    import json
    ds=Windows93('train',ROOT,'smooth93')
    assert len(ds.epoch(1))==1920*12
    if (recovery/'manifest.json').exists():
        ds.add_recovery(recovery)
        with pytest.raises(ValueError):
            ds.resolve(('recover_brake_00_0',12),None)
    keys=ds.epoch(2)
    for a,b in zip(keys[::2],keys[1::2]):
        assert a[0]==b[0] and b[1]-a[1]==12
        assert int(a[0].split('_')[-2])<40
    if ds.recovery:
        assert sum(k[0].startswith('recover_') for k in keys)==640
    pairs=[('drawer_00_1',60),('drawer_00_1',72)]
    if ds.recovery:
        pairs.extend([('recover_brake_00_0',24),('recover_brake_00_0',36)])
    loads=ROOT/'loads'
    b=collate(ds,pairs,None,(loads,json.loads((loads/'index.json').read_bytes())['files']),'tiny')
    assert b.valid[1].sum()==8 and b.targets.phase[1,:,1].sum()==8
    assert b.actions.shape==(len(pairs),20,32)
    assert not np.asarray(b.actions[...,7:]).any()
    assert not np.asarray(b.motion).any()
    assert not b.history[:,-1,23:29].any()
    a=ds.air.adapter('unused')
    decoded=a.decode(b.actions,b.history[:,-1,:6])
    np.testing.assert_allclose(decoded[::2,12:,:6],decoded[1::2,:8,:6],atol=3e-6)
