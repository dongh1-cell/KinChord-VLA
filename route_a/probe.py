"""Offline finite-difference teacher for closed-loop joint response."""
import argparse
from pathlib import Path
import mujoco
import numpy as np

from .environment import AliciaMPickPlaceEnv, action7_to_ctrl8, plan_expert_trajectory


def response_matrix(env, commands, eps=1e-3):
    """S[h-1,i,j] = d qdot_i(t+h) / d first_position_target_j, in 1/s."""
    if not eps > 0 or len(commands) == 0:
        raise ValueError("Require positive epsilon and a nonempty future")
    model = env.model
    controls = np.stack([action7_to_ctrl8(model, u) for u in commands])
    lo, hi = model.actuator_ctrlrange[:6].T
    if np.any(controls[0,:6]-eps <= lo) or np.any(controls[0,:6]+eps >= hi):
        raise ValueError("Perturbation would cross a servo limit")
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, flag))
    mujoco.mj_getState(model, env.data, state, flag)
    velocities = np.empty((2, len(commands), 6, 6))
    contacts = np.empty((2, len(commands), 6, env.substeps), dtype=int)
    for j in range(6):
        for sign, offset in enumerate((-eps,eps)):
            d = mujoco.MjData(model)
            mujoco.mj_setState(model, d, state, flag)
            for k,u in enumerate(controls):
                d.ctrl[:] = u
                if k == 0:
                    d.ctrl[j] += offset
                for tick in range(env.substeps):
                    mujoco.mj_step(model, d)
                    contacts[sign,k,j,tick] = d.ncon
                velocities[sign,k,:,j] = d.qvel[:6]
    return (velocities[1]-velocities[0])/(2*eps), (contacts[0]!=contacts[1]).any(axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=41006)
    args = parser.parse_args()
    env = AliciaMPickPlaceEnv(render=False)
    samples = {}
    try:
        env.reset(args.seed)
        plan = plan_expert_trajectory(env)
        for k, action in enumerate(plan):
            if k in (8, 32, 50, 68, 91):
                a, c = response_matrix(env, plan[k:k+4])
                b, d = response_matrix(env, plan[k:k+4], eps=5e-4)
                samples[f"S{k}"], samples[f"half{k}"], samples[f"contact{k}"] = a, b, c|d
                norm = max(np.linalg.norm(a),1e-12)
                off = np.linalg.norm(a*(1-np.eye(6))) / norm
                print(f"step={k} off_diagonal_norm_fraction={off:.4f} "
                      f"relative_change={np.linalg.norm(a-b)/norm:.4g} contact_count_changed={(c|d).any()}")
            env.step(action)
    finally:
        env.close()
    Path("outputs").mkdir(exist_ok=True)
    np.savez("outputs/probe_%d.npz" % args.seed, **samples)


if __name__ == "__main__":
    main()
