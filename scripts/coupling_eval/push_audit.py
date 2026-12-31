"""Replay the selected push sources and separate joint-angle and gripper drift."""
import json
import numpy as np
from route_a.feedback92 import Simulator, WARM
from generate import OUT, TASKS, plan, root, manifest, digest, check


def main():
    sim = Simulator('push', render=False)
    results = []
    try:
        for row in manifest('smooth93'):
            g, b = row['group'], row['branch']
            if row['task'] != 'push' or g >= 45:
                continue
            branch, t, _ = plan(g, TASKS.index('push'))
            if b % 4 != branch:
                continue
            p = root('smooth93') / 'episodes' / (row['id'] + '.npz')
            check(digest(p) == row['sha256'], row['id'])
            with np.load(p) as f:
                cmd, state = f['sent'][WARM:], f['state']
            d, _ = sim.run(g, b, mode='replay', replay=cmd, details=True)
            check(not any(w.number for w in sim.d.warning), row['id'])
            diff = abs(state[:WARM+t+1] - d['state'][:WARM+t+1])
            results.append(dict(id=row['id'], max_angle_rad=float(diff[:, :6].max()),
                                max_gripper=float(diff[:, 6].max())))
    finally:
        sim.close()
    check(len(results) == 90, 'coverage')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'push_audit.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
