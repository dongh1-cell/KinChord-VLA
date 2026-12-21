"""Physical history and interval labels for Alicia-M and Alicia-D episodes."""
import argparse
from pathlib import Path
import mujoco
import numpy as np

from .environment import AliciaMPickPlaceEnv, plan_expert_trajectory, action7_to_ctrl8


def relations(jac, speed):
    gram = jac.T @ jac
    return gram, gram * np.outer(speed, speed)


def feedback_features(env, states, *, timestamps=None):
    """Use consecutive feedback, defaulting to uniform 20 Hz for simulation."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 7 or len(states) == 0:
        raise ValueError("Expected a nonempty [time,7] feedback sequence")
    dt = .05
    if timestamps is not None:
        timestamps = np.asarray(timestamps,dtype=np.float64)
        if timestamps.shape != (len(states),):
            raise ValueError("Expected one timestamp per observation")
        dt = np.diff(timestamps)[:, None]
        if len(dt) != len(states)-1 or not np.all(np.isfinite(dt) & (dt > 0)):
            raise ValueError("Expected strictly increasing observation times")
    speed = np.vstack((np.zeros(6), np.diff(states[:, :6], axis=0) / dt))
    scratch = mujoco.MjData(env.model)
    jp, jr = np.empty((2, 3, env.model.nv))
    edges = []
    for q, v in zip(states[:, :6], speed, strict=True):
        scratch.qpos[:6] = q
        mujoco.mj_kinematics(env.model, scratch)
        mujoco.mj_comPos(env.model, scratch)
        mujoco.mj_jacSite(env.model, scratch, jp, jr, env.site_id)
        gp, cp = relations(jp[:, :6], v)
        gr, cr = relations(jr[:, :6], v)
        edges.append(np.stack([gp, gr, cp, cr], axis=-1))
    return speed, np.asarray(edges)


def feedback_history(env, states, sent):
    """Match Phase 3 preprocessing at decision time. Nine prior sends cover two lags."""
    if len(states) != len(sent) + 1:
        raise ValueError("Expected one more observation than previous commands")
    state = np.asarray(states[-10:])
    qvel, edges = feedback_features(env, state)
    previous = np.asarray(sent[-9:]).reshape(-1, 7)
    return history_at(dict(state=state, sent=previous, qvel=qvel, edges=edges), len(previous))


def snapshot(env):
    # mj_step leaves the kinematics at the previous substep; update a scratch
    # data object so that collecting labels cannot change a simulated rollout.
    m, d = env.model, env.data
    tmp = mujoco.MjData(m)
    tmp.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, tmp)
    mujoco.mj_comPos(m, tmp)
    jp, jr = np.empty((2, 3, m.nv))
    mujoco.mj_jacSite(m, tmp, jp, jr, env.site_id)
    speed = d.qvel[:6].copy()
    gp, cp = relations(jp[:, :6], speed)
    gr, cr = relations(jr[:, :6], speed)
    return speed, np.stack([gp, gr, cp, cr], axis=-1)


def record(env, seed, *, perturb_rad=0.):
    obs = env.reset(seed)
    actions = np.asarray(plan_expert_trajectory(env))
    if perturb_rad:
        # Independent zero-mean command noise, simulation only.
        rng = np.random.default_rng([seed, 175])
        actions[:,:6] += rng.uniform(-perturb_rad, perturb_rad, (len(actions),6))
    data = {k: [] for k in ("state", "qvel", "edges", "sent", "time", "velocity500", "time500")}
    if env.renderer is not None:
        data.update(overview=[], wrist_d405=[])
    def log(d):
        data["velocity500"].append(d.qvel[:6].copy())
        data["time500"].append(d.time)
    log(env.data)
    for command in actions:
        speed, edges = snapshot(env)
        data["state"].append(obs["state"])
        data["qvel"].append(speed)
        data["edges"].append(edges)
        data["time"].append(env.data.time)
        for view in ("overview", "wrist_d405"):
            if view in data:
                data[view].append(obs[view])
        ctrl = action7_to_ctrl8(env.model, command)
        data["sent"].append(np.r_[ctrl[:6], np.clip(command[6], 0, 1000)])
        obs = env.step(command, on_substep=log)
    data["time"].append(env.data.time)
    data["state"].append(obs["state"])
    return {k: np.asarray(v) for k,v in data.items()} | dict(
        request=np.asarray(actions), seed=seed, success=env.evaluate()["success"])


def history_at(data, t):
    """At decision t only commands through t-1 and observations through t exist."""
    if not 0 <= t <= len(data["sent"]):
        raise IndexError(t)
    past = np.arange(t-7, t+1)
    valid = past >= 0
    i = np.maximum(past, 0)
    current = data["state"][i]
    prev = current.copy()
    prev[i > 0] = data["sent"][i[i > 0]-1]
    delta = np.zeros_like(prev)
    delta[i >= 2] = prev[i >= 2] - data["sent"][i[i >= 2]-2]
    q = current[:,:6]
    age = np.broadcast_to(data["age"][i, None], q.shape) if "age" in data else np.zeros_like(q)
    nodes = np.stack([np.sin(q), np.cos(q), data["qvel"][i], prev[:,:6]-q,
                      delta[:,:6], age], axis=-1)
    grip = np.stack([current[:,6],prev[:,6]], axis=-1)/1000
    history = (nodes, data["edges"][i], grip)
    return tuple(np.where(valid.reshape((8,)+(1,)*(a.ndim-1)), a, 0).astype("f")
                 for a in history) + (valid,)


def window(data, t):
    """Left-pad past, right-pad labels. t indexes the first future command."""
    n = len(data["sent"])
    if not 0 <= t < n:
        raise IndexError(t)
    history = history_at(data, t)
    end = min(t+20, n)
    actions = np.zeros((20,7), dtype="f")
    actions[:end-t] = data["sent"][t:end]
    actions[:end-t,:6] -= data["state"][t,:6]
    dt = np.diff(data["time"][t:end+1])
    expected = .05
    if "source_frame" in data:
        expected = np.diff(data["source_frame"][t:end+1])/30.
        if not np.all(np.isin(np.rint(expected*30), (1,2))):
            raise ValueError("Missing 30 Hz source frames")
    if not np.allclose(dt, expected):
        raise ValueError("Expected contiguous 20 Hz samples")
    velocity = np.zeros((20,6), dtype="f")
    velocity[:end-t] = np.diff(data["state"][t:end+1,:6],axis=0)/dt[:,None]
    return history, actions, velocity, np.arange(20) < end-t


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=41006)
    p.add_argument("--rgb", action="store_true")
    args = p.parse_args()
    env = AliciaMPickPlaceEnv(render=args.rgb)
    try:
        demo = record(env, args.seed)
        out = Path("outputs") / f"expert_{args.seed}.npz"
        out.parent.mkdir(exist_ok=True)
        np.savez_compressed(out, **demo)
        print(out, "success", demo["success"], {k:v.shape for k,v in demo.items() if hasattr(v, "shape")})
    finally:
        env.close()
