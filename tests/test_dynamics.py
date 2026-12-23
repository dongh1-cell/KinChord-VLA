import jax
import jax.numpy as j
import numpy as np
from route_a.dynamics import Dynamics,prepare,objective
from route_a.dyn_train import schedule,windows


def obs(rows):
    return prepare(rows,j.zeros((len(rows),32,6),bool),j.ones(len(rows),bool))


def test_labels_are_private():
    rows = j.zeros((2,54,92))
    future = rows.at[:,34:,:6].set(5).at[:,34:,12:].set(8)
    future = future.at[:,33,12:18].set(8).at[:,33,22:29].set(8)
    for x,y in zip(obs(rows),obs(future),strict=True):
        np.testing.assert_array_equal(x,y)
    probe = obs(rows.at[:,32,12:18].set(3).at[:,33,6:12].set(.1))
    np.testing.assert_allclose(probe.nodes[:,-1,:,7],3)
    np.testing.assert_allclose(probe.commands[:,0,6:],2)


def test_missing_load_and_mask():
    rows = j.ones((1,54,92))
    hidden = j.zeros((1,32,6),bool).at[:,:,4].set(True)
    x = prepare(rows,hidden,j.zeros(1,bool))
    np.testing.assert_array_equal(x.edges[...,4],0)
    np.testing.assert_array_equal(x.edges[:,:,4,:,:],0)
    np.testing.assert_array_equal(x.edges[:,:,:,4,:],0)
    np.testing.assert_array_equal(x.nodes[:,:,4,:-1],0)
    np.testing.assert_array_equal(x.nodes[...,7:9],0)


def test_anchor_sampling():
    records = []
    for epoch in range(12):
        ids,start = schedule(200,epoch)
        assert len(ids)==800 and min(start)>=0 and max(start)<=147
        records.extend(zip(ids,start))
    assert len(set(records))==9600
    data = np.broadcast_to(np.arange(201)[None,:,None],(200,201,92))
    x = windows(data,ids[:200],start[:200],4)
    np.testing.assert_array_equal(x[:,:,33,0].reshape(-1),start[:200]+33)


def test_causal_decoder_and_gradient():
    model = Dynamics(32,1,4)
    key = jax.random.PRNGKey(0)
    rows = jax.random.normal(key,(2,54,92))*.01
    x = obs(rows)
    p = model.init(key,x)
    a,z = model.apply(p,x)
    b,z2 = model.apply(p,obs(rows.at[:,43:,6:12].set(9)))
    assert z.shape==(2,7,32)
    np.testing.assert_array_equal(z,z2)
    for k in ('velocity','torque','error','xyz','contact'):
        np.testing.assert_array_equal(a[k][:,:10],b[k][:,:10])
    loss,g = jax.jit(jax.value_and_grad(lambda w:objective(model,w,rows,key,True)[0]))(p['params'])
    assert np.isfinite(loss)
    for name in ('encoder','decoder'):
        norm = sum(float(j.sum(v**2)) for v in jax.tree.leaves(g[name]))
        assert np.isfinite(norm) and norm>0
