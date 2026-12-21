"""Run a real RGB + feedback window through a small, randomly initialized pi05."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from .inputs import Adapter
from .model import config, RouteA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", type=Path)
    parser.add_argument("--audit",type=Path,default=Path("tests/synthetic_stats.json"))
    args = parser.parse_args()
    cfg = replace(config(small=True),max_token_len=200)
    key = jax.random.key(13)
    adapter = Adapter(json.loads(args.audit.read_text(encoding="utf8")))
    with np.load(args.demo) as data:
        obs, actions, hist, y, mask = adapter.example(data,16)
    net = RouteA(cfg.create(key), cfg, "D", key)
    # Train the new modules only for this graph check. The gate must learn
    # before gradients can reach the inner encoder weights.
    def new_parameters(path, value):
        return path[0] in {"physics", "response"}

    @nnx.value_and_grad(argnums=nnx.DiffState(0, new_parameters))
    def objective(m):
        return m.loss(key, obs, actions, hist, y, mask, train=False)[0]

    for step in range(2):
        loss, grad = objective(net)
        stats = {k:float(jnp.linalg.norm(g)) for k,g in {
            "gate":grad.physics.gate.value,
            "edge":grad.physics.edge.kernel.value,
            "response":grad.response.kernel.value}.items()}
        print(f"step={step} loss={float(loss):.6f} gradient_norm={stats}")
        assert np.isfinite(float(loss)) and np.isfinite(list(stats.values())).all()
        assert stats["gate"] > 0 and stats["response"] > 0
        if step:
            assert stats["edge"] > 0
        params = nnx.state(net, new_parameters)
        nnx.update(net, jax.tree.map(lambda p,g: p-0.001*g, params, grad))
    result = net.sample(key, obs, hist, num_steps=2)
    assert result.shape == (1,20,32) and jnp.isfinite(result).all()
    print("sample", result.shape)


if __name__ == "__main__":
    main()
