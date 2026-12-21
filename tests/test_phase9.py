import numpy as np
import pytest
import json

from route_a.data import feedback_features, window
from route_a.environment import AliciaMPickPlaceEnv


def test_irregular_feedback_and_cutoffs():
    env = AliciaMPickPlaceEnv(render=False)
    try:
        ids = np.arange(33)*3//2
        time = ids/30
        q = env.reset(41006)["state"] + time[:,None]*.25
        u = q[:-1]+.005
        speed, edges = feedback_features(env,q,timestamps=time)
        with pytest.raises(ValueError):
            feedback_features(env,q,timestamps=np.zeros(len(time)))
    finally:
        env.close()
    d = dict(time=time,source_frame=ids,state=q,sent=u,qvel=speed,edges=edges,
             age=np.arange(len(ids))*.05-time)
    h,a,v,mask = window(d,9)
    np.testing.assert_allclose(v,.25)
    np.testing.assert_allclose(h[0][:,:,2],.25)
    np.testing.assert_allclose(h[0][:,0,5],(np.arange(8)%2)/60,atol=1e-7)
    np.testing.assert_allclose(h[0][-1,:,3],u[8,:6]-q[9,:6])
    assert mask.all() and window(d,31)[-1].sum()==1
    u[9:] += 2.
    q[10:] += 3.
    h2,a2,v2,_ = window(d,9)
    for x,y in zip(h,h2,strict=True):
        np.testing.assert_array_equal(x,y)
    assert not np.array_equal(a,a2) and not np.array_equal(v,v2)
    ids[11] += 5
    with pytest.raises(ValueError):
        window(d,9)


def test_transfer_uses_only_matched_projector(tmp_path):
    from route_a.pilot import save, digest
    from route_a.train_prefix import transfer_v4, datasets
    weights = {"projection":np.arange(4,dtype=np.float32)}
    save(tmp_path/"weights.npz",15,weights)
    cfg = dict(arm="V4",source="expert",dataset="public")
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    receipt = dict(step=15,sha256=digest(tmp_path/"weights.npz"))
    (tmp_path/"trained.json").write_text(json.dumps(receipt))
    result = transfer_v4(tmp_path,weights,"expert","public")
    np.testing.assert_array_equal(result["projection"],weights["projection"])
    with pytest.raises(ValueError):
        transfer_v4(tmp_path,weights,"other","public")
    with pytest.raises(ValueError):
        transfer_v4(tmp_path,weights,"expert","other")
    with pytest.raises(ValueError):
        datasets(zero_edges=True)
