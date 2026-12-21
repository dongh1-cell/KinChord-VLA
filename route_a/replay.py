"""Replay saved T0/V1 commands in the local scene and audit measured motion."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .environment import AliciaMPickPlaceEnv
from .assets import REV
import mujoco


def compare(signal, cross):
    mag = np.linalg.norm(signal, axis=-1)
    return dict(ratio=float(np.median(mag[cross]) / np.median(mag[~cross])),
                peak=bool(cross[mag.argmax()]))


def replay(env, data):
    row = data["rows"]["0"]
    env.reset(data["scene"])
    u = np.array([v["action"] for v in row["trace"]])
    q = [env.data.qpos[:6].copy()]
    v = [env.data.qvel[:6].copy()]
    errors = []
    for command, saved in zip(u, row["trace"], strict=True):
        obs = env.step(command, on_substep=lambda d: v.append(d.qvel[:6].copy()))
        errors.append(np.linalg.norm(obs["cube_xyz"] - saved["cube"]))
        q.append(obs["state"][:6])
    # Command k drives interval [k,k+1]. Feedback at k+1 is paired with k.
    phase = np.arange(3, len(u)) % 12
    result = dict(seed=data["meta"]["seed"], arm=data["meta"]["arm"],
                  scene=data["scene"], role=data["role"],
                  max_cube_error_mm=float(max(errors)*1000),
                  same_outcome=bool(env.evaluate()["success"] == row["final"]["success"]),
                  command=compare(np.diff(u[:,:6], n=3, axis=0)/.05**3, phase < 3),
                  feedback=compare(np.diff(q[1:], n=3, axis=0)/.05**3, phase < 3))
    # Centered velocity second difference. Exclude first and last 150 ms.
    indices = np.arange(1, len(v)-1)
    valid = (indices >= 75) & (indices < len(v)-75)
    # Compare the first 150 ms after each replan with remaining times.
    boundary = indices[valid] % 300 < 75
    for hz in (8, 20, 40):
        filtered = sosfiltfilt(butter(4, hz, fs=500, output="sos"), v, axis=0)
        result[f"vel_{hz}hz"] = compare(np.diff(filtered, n=2, axis=0)[valid]/.002**2, boundary)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("datasets/replay/handoff"))
    parser.add_argument("--out", type=Path, default=Path("outputs/replay.json"))
    args = parser.parse_args()
    env = AliciaMPickPlaceEnv(render=False)
    rows = []
    try:
        for arm in ("T0","V1"):
            for path in sorted(args.root.glob(f"[0-9]*/{arm}/*.json")):
                rows.append(replay(env, json.loads(path.read_text(encoding="utf8"))))
    finally:
        env.close()
    if not rows:
        raise FileNotFoundError(args.root)
    info = dict(n=len(rows), mujoco=mujoco.__version__, revision=REV,
                identical_outcomes=sum(r["same_outcome"] for r in rows),
                max_cube_error_mm=max(r["max_cube_error_mm"] for r in rows))
    for group in ("all", "control"):
        cohort = [r for r in rows if group == "all" or r["role"] == group]
        if not cohort:
            continue
        stats = {"n":len(cohort)}
        for key in ("command","feedback","vel_8hz","vel_20hz","vel_40hz"):
            stats[key] = dict(median_ratio=float(np.median([r[key]["ratio"] for r in cohort])),
                              peak_count=sum(r[key]["peak"] for r in cohort))
        info[group] = stats
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=info, rows=rows), indent=2, allow_nan=False))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
