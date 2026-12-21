import numpy as np
import pytest
from route_a.environment import AliciaMPickPlaceEnv, plan_expert_trajectory
from route_a.data import record, window, history_at
from route_a.probe import response_matrix


def test_sim_window_and_fork():
    env = AliciaMPickPlaceEnv(render=False)
    try:
        env.reset(41006)
        before = env.data.qpos.copy()
        matrix, changed = response_matrix(env, plan_expert_trajectory(env)[:4])
        assert matrix.shape == (4,6,6) and np.linalg.norm(matrix) > 0
        np.testing.assert_array_equal(env.data.qpos, before)
        data = record(env, 41006)
    finally:
        env.close()
    assert data["success"] and len(data["time500"]) == 2701
    np.testing.assert_allclose(data["qvel"], data["velocity500"][:-1:25])
    hist, a, y, mask = window(data, 0)
    assert hist[-1].sum() == 1 and mask.all()
    np.testing.assert_allclose(a[:,:6]+data["state"][0,:6],data["sent"][:20,:6],atol=1e-6)
    np.testing.assert_allclose(y.sum(0)*.05,data["state"][20,:6]-data["state"][0,:6],atol=1e-6)
    assert window(data,107)[-1].sum() == 1
    for t in (0,1,17):
        online = {k:data[k][:t+1] for k in ("state","qvel","edges")}
        online["sent"] = data["sent"][:t]
        for x,z in zip(window(data,t)[0], history_at(online,t), strict=True):
            np.testing.assert_array_equal(x,z)
        future = data["sent"].copy()
        future[t:] += 123
        for x,z in zip(window(data,t)[0],window(dict(data,sent=future),t)[0],strict=True):
            np.testing.assert_array_equal(x,z)
    with pytest.raises(IndexError):
        window(data,108)
