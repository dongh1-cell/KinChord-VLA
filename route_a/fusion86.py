"""Matched continuation from L1 with joint tokens and attention LoRA."""
import argparse
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax

from .inputs import Adapter
from .motion85 import Trial, init_projection, prefix
from .motion_data import SEEDS, STEPS, digest, plan, write
from .motion_protocol import SOURCE, V1_DATA, V1_HASH, audit, example, protocol, read
from .motion_report import summarize
from .pilot import DATA
from .prefix import attention_params, prefix_params, restore, setup

OLD = Path("outputs/motion85")
V4 = "b8d306f2c0fd9412814136c6dcdad14b54f95d2394709c02bd44c2f4c26f5879"
L1 = {
    8501: "1af7a35ba1cb245ff996d7a52e414c4718913885bff441f5b094320744aea017",
    8502: "d748eb007768d00818bba7ec86c92b28c9b661d8253ea17db8561da5aea43fc2",
    8503: "86d984f5c4e428ee58f3460f4a2b650dc32c121c490f3b0b3c9e4756d4796fe0",
}
ARMS = ("F1", "M1", "P1")
EVAL = (*ARMS, "F1-off", "F1-zero")
PAIRS = (("F1","M1"), ("F1","P1"), ("F1","L1"), ("M1","L1"),
         ("P1","L1"), ("F1","F1-off"), ("F1","F1-zero"))


def report(run):
    names = [f"{arm}_{seed}" for seed in SEEDS for arm in (*EVAL, "L1")]
    return summarize(run, arms=names, comparisons=PAIRS)


def fused(model, projection, history, x, use_joint):
    motion, available, layout = prefix(projection, x)
    joints, valid = model.tokens(history, masked=jnp.logical_not(use_joint))
    return (jnp.concatenate((motion[:, :1], joints), axis=1),
            jnp.concatenate((available[:, :1], valid), axis=1), layout)


def flags(arm):
    if arm not in EVAL:
        raise ValueError(arm)
    return arm not in ("M1", "F1-off"), arm != "P1"


def gated(tree, active):
    return jax.tree.map(lambda t: jnp.where(active, t, jax.lax.stop_gradient(t)), tree)


class Fusion(Trial):
    report = staticmethod(report)

    def __init__(self, run):
        self.run = run
        self.adapter = Adapter(read(DATA/"norm_stats.json"))
        graph, initial, fixed = setup(SOURCE, "V1")
        model = nnx.merge(graph, restore(SOURCE/"V1", initial), fixed)
        model.eval()
        att = nnx.All(nnx.Param, attention_params)
        joint = nnx.All(nnx.Param, prefix_params)
        graph, self.att, template, self.fixed = nnx.split(model, att, joint, ...)
        self.joint = restore(SOURCE/"V4", template)
        # No weight decay. Disabled groups get exactly zero updates from fresh Adam.
        self.tx = optax.chain(optax.clip_by_global_norm(1.), optax.adam(
            optax.warmup_cosine_decay_schedule(1e-6, 1e-5, 60, STEPS, 1e-6)))

        def build(p, f):
            base, use_joint, tune = f
            return nnx.merge(graph, gated(p["att"], tune), gated(p["joint"], use_joint), base)

        def loss(p, f, key, batch):
            obs, a, h, y, mask, x = batch
            policy = build(p, f)
            extra = fused(policy, p["motion"], h, x, f[1])
            return policy.expert.loss(jax.random.fold_in(key, 86), obs, a, h, y, mask,
                                      train=False, metrics=True, extra_prefix=extra)

        def sample(p, f, key, obs, h, x, enabled):
            policy = build(p, f)
            extra = fused(policy, p["motion"], h, x, f[1])
            return policy.expert.sample(key, obs, h, extra_prefix=extra)

        def baseline(p, f, key, obs, h, x):
            return build(p, f).expert.sample(key, obs, h, extra_prefix=prefix(p["motion"], x))

        def update(state, grads):
            p, opt = state
            g = jax.tree.map(lambda *xs: sum(xs)/len(xs), *grads)
            updates, opt = self.tx.update(g, opt, p)
            return (optax.apply_updates(p, updates), opt), optax.global_norm(g)

        self.gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))
        self.validate = jax.jit(loss)
        self.sample = jax.jit(sample)
        self.baseline = jax.jit(baseline)
        self.update = jax.jit(update)

    def training_inputs(self, arm, seed):
        self.frozen = (self.fixed, *flags(arm))
        keys = plan(SEEDS[(SEEDS.index(seed)+1) % len(SEEDS)], True)
        motion = restore(OLD/f"L1_{seed}", init_projection(seed, 2048))
        return keys, dict(att=self.att, joint=self.joint, motion=motion)

    def check_weights(self, arm, p, init):
        changes = {}
        for group in p:
            changes[group] = any(not np.array_equal(a,b) for a,b in zip(
                jax.tree.leaves(p[group]), jax.tree.leaves(init[group]), strict=True))
        assert changes == dict(att=flags(arm)[1], joint=flags(arm)[0], motion=True), changes
        self.status("checked_updates", arm=arm, changes=changes)

    def evaluate(self, arm, seed, p):
        self.frozen = (self.fixed, *flags(arm))
        super().evaluate(arm, seed, p)

    def preflight(self):
        _, p = self.training_inputs("F1", SEEDS[0])
        batch = example(self.adapter, ("moving",210000,12), "real")
        obs, _, h, _, _, x = batch
        key = jax.random.key(42)
        args = key, obs, h, x
        ref = self.baseline(p, self.frozen, *args)
        masked = self.sample(p, (self.fixed, *flags("M1")), *args, True)
        full = self.sample(p, self.frozen, *args, True)
        err = float(jnp.max(jnp.abs(ref-masked)))
        effect = float(jnp.max(jnp.abs(full[...,:7]-masked[...,:7])))
        assert err <= 1e-5 and np.isfinite(effect) and effect > 1e-5, (err,effect)
        self.baseline.clear_cache()
        norms = {}
        for arm in ARMS:
            _, grad = self.gradient(p, (self.fixed, *flags(arm)), key, batch)
            norms[arm] = {k:float(optax.global_norm(g)) for k,g in grad.items()}
            for k, active in zip(("joint","att","motion"), (*flags(arm),True)):
                v = norms[arm][k]
                assert np.isfinite(v) and (v > 0 if active else v == 0), norms
        info = dict(masked_max=err, joint_effect=effect, gradients=norms,
                    counts={k:sum(t.size for t in jax.tree.leaves(v)) for k,v in p.items()})
        write(self.run/"preflight.json", info)
        self.status("preflight", **info)


def main(run):
    assert jax.default_backend()=="gpu" and mujoco.__version__=="2.3.7"
    assert digest(DATA/"manifest.json")==V1_DATA
    assert digest(DATA/"norm_stats.json")==read(DATA/"manifest.json")["norm_sha256"]
    assert digest(SOURCE/"V1/weights.npz")==V1_HASH
    assert digest(SOURCE/"V4/weights.npz")==V4
    for seed, sha in L1.items():
        assert digest(OLD/f"L1_{seed}/weights.npz")==sha
    cfg = dict(protocol(), arms=ARMS, initialization="V1 + V4 joint + seed L1", v4=V4,
               l1=L1, lr=1e-5, intervention=EVAL[3:], comparisons=PAIRS,
               order="next cyclic large plan, noise folded with 86, train three then evaluate five")
    assert read(OLD/"protocol.json")["data"]==cfg["data"]
    path = run/"protocol.json"
    if path.exists() and read(path)!=json.loads(json.dumps(cfg)):
        raise ValueError("Protocol changed")
    write(path, cfg)
    write(run/"audit.json", audit())
    trial = Fusion(run)
    trial.preflight()
    for seed in SEEDS:
        params = {arm:trial.train(arm, seed) for arm in ARMS}
        for arm in EVAL:
            trial.evaluate(arm, seed, params[arm.split("-")[0]])
    assert report(run)["complete"]
    trial.status("DONE")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(**vars(parser.parse_args()))
