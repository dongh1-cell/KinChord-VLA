import numpy as np
from route_a.joint89 import history


def test_physics_history_excludes_upcoming_command_and_future_feedback():
    rng = np.random.default_rng(1)
    data = dict(state=rng.normal(size=(91,7)),sent=rng.normal(size=(90,7)),
                edges=rng.normal(size=(90,6,6,4)))
    tau = rng.normal(size=(90,6))
    m = rng.normal(size=(90,6,6))
    for t in [82,34,10]:
        h = history(data,t,tau,m)
        assert h.shape==(1,34,92)
        np.testing.assert_allclose(h[0,-2,12:18],tau[t-1])
        np.testing.assert_allclose(h[0,-1,:6],data['state'][t,:6])
        np.testing.assert_allclose(h[0,-1,29:35],data['edges'][t,0,:,0])
        np.testing.assert_allclose(h[0,-1,71:77],m[t,0,:])
        data['state'][t+1:] = np.nan
        data['sent'][t:] = np.nan
        tau[t:] = np.nan
        m[t+1:] = np.nan
        np.testing.assert_array_equal(h,history(data,t,tau,m))
        if t==10:
            np.testing.assert_allclose(h[0,0,6:12],data['state'][0,:6])
            np.testing.assert_array_equal(h[0,0,12:18],0)
