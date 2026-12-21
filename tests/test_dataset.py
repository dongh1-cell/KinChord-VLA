import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from route_a.data import feedback_features, feedback_history
from route_a.dataset import Dataset, load_episode
from route_a.environment import AliciaMPickPlaceEnv
from route_a.check_receipt import verify


def test_phase3_receipts(tmp_path):
    index, stats, receipt = [tmp_path/name for name in ("manifest.json", "norm_stats.json", "audit.json")]
    stats.write_text(json.dumps({"stats":{"actions":{"count":2}}}))
    norm_hash = hashlib.sha256(stats.read_bytes()).hexdigest()
    episodes = [dict(group="one",split="train"),dict(group="two",split="validation")]
    def write_index():
        index.write_text(json.dumps(dict(episodes=episodes,norm_sha256=norm_hash)))
        receipt.write_text(json.dumps(dict(passed=True,train=dict(valid_targets=2),
                                           norm_sha256=norm_hash,
                                           manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest())))
    write_index()
    verify(receipt,index,stats)
    index.write_bytes(b"{}")
    with pytest.raises(ValueError, match="audit"):
        verify(receipt,index,stats)
    episodes[1]["group"] = "one"
    write_index()
    with pytest.raises(ValueError, match="crosses"):
        verify(receipt,index,stats)

    # Also check the original audit when working in a checkout with local records.
    docs = Path(__file__).resolve().parents[1] / "docs"
    if (docs/"phase3.json").exists():
        verify(docs/"phase3.json",docs/"phase3-index.json",docs/"phase3-norm.json")


def test_window_offsets_and_online_inputs(tmp_path, monkeypatch):
    class Processor:
        def encode(self, text, add_bos):
            return [2, 10]

    monkeypatch.setattr("route_a.inputs.tokenizer", Processor)
    stats = Path(__file__).with_name("synthetic_stats.json").read_bytes()
    (tmp_path / "norm_stats.json").write_bytes(stats)
    entry = dict(id="test", task="static", split="train")
    meta = dict(preview=False, version=1, history=8, horizon=20, pre=10, steps=21,
                episodes=[entry], norm_sha256=hashlib.sha256(stats).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    folder = tmp_path / "test"
    folder.mkdir()
    env = AliciaMPickPlaceEnv(render=False)
    try:
        obs = env.reset(41006)
        times = np.arange(32) * .05
        state = obs["state"] + np.square(times[:, None]) * .01
        sent = state[:-1] + times[:-1, None] * .02
        speed, edges = feedback_features(env, state[:-1])
        rgb = np.broadcast_to(np.arange(21, dtype=np.uint8)[:, None, None, None], (21, 4, 4, 3))
        arrays = dict(state=state, sent=sent, time=times, qvel=speed, edges=edges,
                      overview=rgb, wrist_d405=255-rgb)
        for name, x in arrays.items():
            np.save(folder / (name+".npy"), x)
        ds = Dataset(tmp_path, "train", task="static")
        assert len(ds) == 21
        for j in (0, 1, 15, 20):
            t = j + 10
            hist, _, v, valid = ds.raw(j)
            online = feedback_history(env, state[:t+1], sent[:t])
            for x, z in zip(hist, online, strict=True):
                np.testing.assert_array_equal(x, z)
            np.testing.assert_allclose(v[0], (state[t+1,:6] - state[t,:6]) / .05)
            assert valid.sum() == min(20, 21-j)
        obs, a, _, _, mask = ds.batch([0, 20])
        np.testing.assert_allclose(obs.images["base_0_rgb"][:,112,112,0], [-1,20/127.5-1], atol=1e-6)
        np.testing.assert_allclose(obs.images["left_wrist_0_rgb"][:,112,112,0], [1,235/127.5-1], atol=1e-6)
        assert a.shape == (2,20,32) and mask[1].sum() == 1
        assert np.all(a[1] == a[1,0])
        with pytest.raises(IndexError):
            ds.raw(21)
        with pytest.raises(ValueError, match="Empty split"):
            Dataset(tmp_path, "validation")
        (tmp_path / "norm_stats.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="digest"):
            Dataset(tmp_path, "train")
    finally:
        env.close()
        load_episode.cache_clear()
