"""Phase 5. Paired, simulator-only evaluation on novel scenes, with substep traces."""
import argparse
from collections import deque
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .data import feedback_history
from .environment import AliciaMPickPlaceEnv, action7_to_ctrl8
from .inputs import Adapter
from .moving import MovingTrayEnv
from .pilot import DATA, BASE, create, digest, load, write_json

SCENES = {"static": (AliciaMPickPlaceEnv, 81300), "moving": (MovingTrayEnv, 91400)}
BLOCK = 12
LIMIT = 200


def smoothness(states, sent, speed):
    result = {}
    def measure(name, jerk, boundary):
        magnitude = np.linalg.norm(jerk, axis=1)
        result[name+"_p95"] = float(np.percentile(magnitude, 95))
        result[name+"_boundary"] = float(np.median(magnitude[boundary]))
        result[name+"_inside"] = float(np.median(magnitude[~boundary]))

    for name, series in (("feedback", states[1:]), ("command", sent)):
        jerk = np.diff(series[:, :6], n=3, axis=0) / .05**3
        measure(name, jerk, np.arange(3, len(series)) % BLOCK < 3)
    idx = np.arange(1, len(speed)-1)
    keep = (idx >= 75) & (idx < len(speed)-75)
    for hz in (8, 20, 40):
        v = sosfiltfilt(butter(4, hz, fs=500, output="sos"), speed, axis=0)
        jerk = np.diff(v, n=2, axis=0)[keep] / .002**2
        measure(f"jerk{hz}", jerk, idx[keep] % (BLOCK*25) < 75)
    return result


def rollout(env, scene, adapter, policy, swapped=None, *, motion=None):
    obs = env.reset(scene, history=10) if isinstance(env, MovingTrayEnv) else env.reset(scene)
    states, sent = [obs["state"]], []
    for _ in range(10):
        u = np.r_[env.home_q6, 980.]
        obs = env.step(u)
        states.append(obs["state"])
        sent.append(u)
    velocity = [env.data.qvel[:6].copy()]
    cubes = [obs["cube_xyz"]]
    key = jax.random.fold_in(jax.random.key(2026), scene)
    clipped = 0
    frames = deque(maxlen=5)
    for step in range(LIMIT):
        if motion is not None:
            frames.append(obs["overview"].copy())
        if step % BLOCK == 0:
            history = feedback_history(env, states, sent)
            if swapped is not None:
                end = min(10+step, len(swapped["sent"]))
                history = feedback_history(env, swapped["state"][:end+1], swapped["sent"][:end])
            hist = tuple(jnp.asarray(x[None]) for x in history)
            inputs = adapter.observe(obs["state"], obs["overview"], obs["wrist_d405"])
            noise_key = jax.random.fold_in(key, step//BLOCK)
            if motion is None:
                pred = policy(noise_key, inputs, hist)
            else:
                delta = motion(frames[0], frames[-1], len(frames)==frames.maxlen)
                pred = policy(noise_key, inputs, hist, delta)
            chunk = adapter.decode(pred[0], obs["state"])
            if not np.isfinite(chunk).all():
                raise FloatingPointError("Invalid sampled action")
        request = chunk[step % BLOCK]
        ctrl = action7_to_ctrl8(env.model, request)
        command = np.r_[ctrl[:6], np.clip(request[6], 0, 1000)]
        clipped += int(not np.array_equal(request, command))
        obs = env.step(command, on_substep=lambda d: velocity.append(d.qvel[:6].copy()))
        states.append(obs["state"])
        cubes.append(obs["cube_xyz"])
        sent.append(command)
        if env.evaluate()["success"]:
            break
    arrays = dict(state=np.asarray(states), sent=np.asarray(sent),
                  velocity500=np.asarray(velocity), cube=np.asarray(cubes))
    summary = env.evaluate()
    summary.update(scene=scene, steps=len(sent)-10, clipped=clipped,
                   **smoothness(arrays["state"][10:], arrays["sent"][10:], arrays["velocity500"]))
    return summary, arrays


def evaluate(run, arm, scenes):
    variant = arm[0]
    root = run/variant
    cfg = json.loads((root/"config.json").read_text())
    train = json.loads((root/"trained.json").read_text())
    if (cfg["dataset"] != digest(DATA/"manifest.json") or cfg["base"] != digest(BASE/"_METADATA")
            or train["sha256"] != digest(root/"weights.npz")):
        raise ValueError("Dataset or weights mismatch")
    graph, initial, fixed, info = create(variant, cfg["seed"])
    step, params = load(root/"weights.npz", initial)
    if step != cfg["steps"] or info["initial_lora"] != cfg["initial_lora"]:
        raise ValueError("Mismatched initialization or training length")
    if arm == "D-off":
        params.physics.gate.value = jnp.zeros_like(params.physics.gate.value)

    @jax.jit
    def sample(p, frozen, key, obs, hist):
        model = nnx.merge(graph, p, frozen)
        model.eval()
        return model.sample(key, obs, hist, num_steps=10)

    def policy(key, obs, hist):
        return sample(params, fixed, key, obs, hist)

    adapter = Adapter(json.loads((DATA/"norm_stats.json").read_text()))
    folder = run/"eval"/arm
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for task, (factory, start) in SCENES.items():
        env = factory(render=True)
        try:
            for i in range(scenes):
                scene = start+i
                path = folder/f"{scene}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["weights"] != train["sha256"]:
                        raise ValueError("Stale evaluation")
                else:
                    swapped = None
                    donor = None
                    if arm == "D-swap":
                        donor = start + (i+1) % scenes
                        with np.load(run/"eval"/"D"/f"{donor}.npz") as trace:
                            swapped = {k:trace[k] for k in ("state","sent")}
                    row, arrays = rollout(env, scene, adapter, policy, swapped)
                    row.update(task=task, arm=arm, weights=train["sha256"], donor=donor)
                    np.savez(path.with_suffix(".npz"), **arrays)
                    write_json(path, row)
                rows.append(row)
                print(arm, task, scene, row["success"], row["steps"], flush=True)
        finally:
            env.close()
    write_json(folder/"results.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=["A","B","C","D","D-off","D-swap"])
    parser.add_argument("--scenes", type=int, default=20)
    args = parser.parse_args()
    evaluate(args.run, args.arm, args.scenes)
