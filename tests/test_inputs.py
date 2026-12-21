import json
from pathlib import Path

import numpy as np

from route_a.baseline import features
from route_a.inputs import Adapter, prompt_ids
from route_a.data import record
from route_a.environment import AliciaMPickPlaceEnv


def test_candidate_cutoff():
    env = AliciaMPickPlaceEnv(render=False)
    try:
        data = record(env, 61010, perturb_rad=.003)
    finally:
        env.close()
    a = features(data,4)
    data["sent"][20:] += 1
    data["state"][17:] += 3
    data["qvel"][17:] += 2
    data["edges"][17:] += 1
    b = features(data,4)
    for name in ("axis","geometry","full","grip"):
        np.testing.assert_array_equal(a[name][16],b[name][16])


def test_prompt_and_quantiles(monkeypatch):
    class Capture:
        def encode(self, text, add_bos):
            assert text == "Task: pick up, State: 0 128 255;\nAction: " and add_bos
            return [2,10]
    ids, mask = prompt_ids(Capture(),np.array([-1.,0.,1.]),"pick_up")
    assert len(ids)==200 and mask.sum()==2
    monkeypatch.setattr("route_a.inputs.tokenizer",lambda: Capture())
    adapter = Adapter(json.loads(Path("tests/synthetic_stats.json").read_text()))
    delta = np.array([[.2,.1,.05,.001,.1,.03,500.]])
    anchor = np.array([.1,.1,.1,.1,.1,.1,800.])
    decoded = adapter.decode(adapter.normalize(delta,"actions"), anchor)
    np.testing.assert_allclose(decoded[0,:6],delta[0,:6]+anchor[:6],atol=1e-6)
    assert abs(decoded[0,6]-500)<1e-4
