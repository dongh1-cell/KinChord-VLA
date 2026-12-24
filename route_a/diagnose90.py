"""Recompute scores and separate approach, contact, release and sustained stop errors."""
import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from .score9 import air_score, contact_score
from .tasks9 import WARM


def diagnose(task, group, branch, data):
    tcp = data["tcp"][WARM:]
    err = (tcp - data["reference"]) * 1000
    sign = 1 if branch % 2 else -1
    if task == "insert":
        from .contact9 import scenario
        spec = scenario(task, group, branch)
        score = contact_score(spec, data)
        force = data["force500"][25 * WARM:, 0]
        return score, dict(peak_frame=int(np.argmax(force) // 25))
    score = air_score(task, branch, data)
    if task == "push":
        cube = data["qpos"][WARM:, 8:11]
        along = (cube[:, 0] - data["goal"][0]) * (1000 * sign)
        hits = np.flatnonzero(data["contact"][WARM:])
        return score, dict(
            signed_goal=float(along[-1]), at68=float(along[68]),
            after68=float(along[-1] - along[68]), max_z=float(cube[:, 2].max() * 1000),
            first=int(hits[0]) if hits.size else None, last=int(hits[-1]) if hits.size else None,
            tcp_along=[float(err[i, 0] * sign) for i in (12, 24, 36, 48, 60, 64, 68, 72, 80)],
            cube_along=[float(along[i]) for i in (24, 36, 48, 60, 64, 68, 72, 80)])
    t = 15 if branch >= 2 else 20
    holds = []
    for start, end in [(t, 40), (40 + t, 80)]:
        # 50 ms samples. The official score tolerates frames 0..5 after each stop.
        late = err[start + 6:end + 1]
        bad = np.linalg.norm(late, axis=1) > 3
        axis = data["reference"][start] - data["reference"][start - t]
        axis /= np.linalg.norm(axis)
        holds.append(dict(fail=bool(bad.any()), last=bool(bad[-1]), persistent=bool(bad.all()),
                          frac=float(bad.mean()), along=float((late @ axis).mean()),
                          bias=float(np.linalg.norm(late.mean(0))),
                          scatter=float(np.sqrt(np.var(late, axis=0).sum())),
                          end_mm=float(np.linalg.norm(late[-1])),
                          crossings=int(np.count_nonzero(np.diff(bad)))))
    return score, dict(holds=holds)


def main(archive, out):
    models = ("pi05base01", "joint02")
    scores = {m: {r["id"]: r for r in json.loads((Path("outputs")/m/"results.json").read_bytes())}
              for m in models}
    rows = []
    with tarfile.open(archive) as src:
        for m in models:
            for name, r in scores[m].items():
                if r["task"] not in ("brake", "push", "insert"):
                    continue
                buf = src.extractfile(f"{m}/val89/{name}.npz")
                with np.load(io.BytesIO(buf.read()), allow_pickle=False) as f:
                    score, details = diagnose(r["task"], r["group"], r["branch"], f)
                for k, v in score.items():
                    np.testing.assert_allclose(v, r[k], atol=1e-8, rtol=1e-8, err_msg=name + k)
                rows.append(dict(model=m, **r, **details))
    assert len(rows) == 120
    out.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    for m in models:
        for direction in [0, 1]:
            a = [r for r in rows if r["model"] == m and r["task"] == "push" and r["branch"] % 2 == direction]
            print(m, "push", "-+"[direction], "signed", [round(r["signed_goal"], 1) for r in a])
            for key in ("tcp_along", "cube_along", "after68", "first", "last"):
                print(key, np.round(np.mean([r[key] for r in a], axis=0), 2))
        a = [r for r in rows if r["model"] == m and r["task"] == "brake"]
        for i in (0, 1):
            h = [r["holds"][i] for r in a]
            print(m, "hold", i + 1, {k:round(float(np.mean([r[k] for r in h])), 3) for k in h[0]})


def replay(archive, out):
    """Offline intervention only. Replay the same prefix and splice absolute demo targets."""
    from .eval9 import Episode
    rows = []
    with tarfile.open(archive) as src:
        for task in ("push", "brake"):
            env = Episode(task, render=False)
            try:
                for g in range(40, 45):
                    for b in range(4):
                        name = f"{task}_{g}_{b}"
                        with np.load(Path("datasets/alicia_m_9a")/(name+".npz")) as f:
                            ref = f["sent"][WARM:]
                        for m in ("pi05base01", "joint02"):
                            buf = src.extractfile(f"{m}/val89/{name}.npz")
                            with np.load(io.BytesIO(buf.read())) as f:
                                u, tcp, qpos = f["sent"][WARM:], f["tcp"], f["qpos"]
                            for cut in (80, 72, 60, 48):
                                commands = np.vstack([u[:cut], ref[cut:]])
                                def policy(t, *_):
                                    return commands[np.minimum(t+np.arange(20), 79)]
                                row, d = env.run(g, b, policy)
                                sl = slice(0, WARM+cut+1)
                                for key, arr in (("tcp", tcp), ("qpos", qpos)):
                                    np.testing.assert_allclose(d[key][sl], arr[sl], rtol=0, atol=1e-7)
                                if task == "brake":
                                    _, details = diagnose(task, g, b, d)
                                    row["hold2_ok"] = not details["holds"][1]["fail"]
                                rows.append(dict(model=m, cut=cut, **row))
            finally:
                env.close()
    out.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    for task in ("push", "brake"):
        for m in ("pi05base01", "joint02"):
            for cut in (80, 72, 60, 48):
                a = [r for r in rows if r["task"] == task and r["model"] == m and r["cut"] == cut
                     and (task == "brake" or r["branch"] % 2)]
                print(task, m, cut, sum(r["success"] for r in a),
                      sum(r["hold2_ok"] for r in a) if task == "brake"
                      else round(float(np.mean([r["goal_mm"] for r in a])), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    (replay if args.replay else main)(args.archive, args.out)
