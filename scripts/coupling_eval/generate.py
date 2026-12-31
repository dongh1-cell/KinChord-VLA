"""Paired J2/J3 interventions for physical response supervision only, never imitation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from challenge97 import TIMES
from pack97 import TASKS, PIN, check, digest, labels, manifest, root, save

OUT = Path("outputs/coupling_eval")
PROFILE = [0.25, 0.625, 1.0, 0.625, 0.25]
AMPS = (0.004, 0.008)


def plan(g, k):
    """Pair both loads, both intervention axes and both signs at each anchor."""
    task = TASKS[k]
    branch = (g + k) % 4
    anchor = TIMES[task][(g // 2 + k) % len(TIMES[task])]
    amp = AMPS[(g // 4 + g + k) % 2]
    return branch, anchor, amp


def job(args):
    import mujoco
    from route_a.feedback92 import Simulator, WARM
    from route_a.joint89 import history
    from route_a.pack93 import extend_history

    k, subset = args
    task = TASKS[k]
    folder = root('smooth93')
    check(mujoco.__version__ == '2.3.7', 'runtime')
    sim = Simulator(task, render=False)
    try:
        rows = []
        for r in subset:
            if (OUT / 'STOP').exists():
                raise InterruptedError('STOP')
            g, b = r['group'], r['branch']
            _, t, amp = plan(g, k)
            at = WARM + t
            source = folder / 'episodes' / (r['id'] + '.npz')
            check(digest(source) == r['sha256'], source)
            with np.load(source, allow_pickle=False) as f:
                u = f['sent'][WARM:].copy()
                state = f['state'][:at+1]
            # Different CPU replay backends can diverge after contacts. Compare all
            # four prefixes to an unmodified rollout from THIS simulator, and store
            # the cross-platform discrepancy separately. Never splice state traces.
            nominal, _ = sim.run(g, b, mode='replay', replay=u, details=True)
            check(not any(w.number for w in sim.d.warning), r['id'])
            np.testing.assert_array_equal(nominal['sent'][WARM:], u)
            prefix = nominal['state'][:at+1]
            np.testing.assert_allclose(prefix[:WARM+1], state[:WARM+1], atol=1e-6, rtol=0)
            drift = np.max(np.abs(prefix[:, :6]-state[:, :6]))
            ref = None
            targets = []
            for axis in (1, 2):
                pair = []
                for sign in (-1, 1):
                    cmd = u.copy()
                    cmd[t:t+5, axis] += sign * amp * np.asarray(PROFILE)
                    d, _ = sim.run(g, b, mode='replay', replay=cmd, details=True)
                    check(not any(w.number for w in sim.d.warning), r['id'])
                    np.testing.assert_array_equal(d['sent'][WARM:], cmd)
                    np.testing.assert_array_equal(d['state'][:at+1], prefix)
                    tau = d['interval_nm'].astype('f')
                    peak = np.abs(d['torque500'].reshape(-1, 25, 6)).max(1)
                    h = extend_history(history(d, at, tau, d['dynamics'][..., 0]), at, peak)[0]
                    if ref is None:
                        ref = h
                    np.testing.assert_array_equal(h, ref)
                    pair.append(labels(task, d, tau, at))
                targets.append(np.stack(pair))
            rows.append((g, k, b, t, amp, ref, np.stack(targets), drift))
        return rows
    finally:
        sim.close()


def validate(d, part):
    groups = set(range(40) if part == 'train' else range(40, 45))
    n = len(groups) * 12
    y, h = d['y'], d['h']
    check(h.shape == (n, 34, 92) and y.shape == (n, 2, 2, 20, 30), part)
    check(np.isfinite(d['drift']).all(), 'archived prefix')
    check(np.isfinite(h).all() and np.isfinite(y).all() and not h[:, -1, 6:18].any(), 'nonfinite or leak')
    check((y[:, :, :, :5, 27] == 1).all(), 'padding in intervention')
    expected = set()
    for g in groups:
        for k in range(6):
            b, t, a = plan(g, k)
            for branch in (b, b+4):
                expected.add((g, k, branch, t, a))
    check(set(zip(*(d[f] for f in ('g', 'k', 'b', 't', 'amp')))) == expected, 'layout coverage')
    truth = np.zeros((n, 2, 20, 6))
    for i in range(2):
        truth[:, i, :5, i+1] = 2 * d['amp'][:, None] * PROFILE
    np.testing.assert_allclose(y[:, :, 1, :, :6] - y[:, :, 0, :, :6], truth, atol=1e-6, rtol=0)
    np.testing.assert_allclose(y[:, 0, :, :, :6].mean(1), y[:, 1, :, :, :6].mean(1), atol=1e-6, rtol=0)
    check((y[..., 27].sum(-1) == np.minimum(20, 80-d['t'])[:, None, None]).all(), 'step mask')


def main(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    check(not any((OUT / f).exists() for f in ('train.npz', 'val.npz', 'manifest.json')), 'Use fresh output')
    by_id = {r['id']: r for r in manifest('smooth93')}
    jobs = []
    for k, task in enumerate(TASKS):
        rows = []
        for g in range(45):
            b, _, _ = plan(g, k)
            for branch in (b, b+4):
                r = by_id[f'{task}_{g:02}_{branch}']
                check(r['accepted'] and r['split'] == ('train' if g < 40 else 'val'), 'source')
                rows.append(r)
        jobs.extend((k, rows[i:i+10]) for i in range(0, len(rows), 10))
    data = []
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for block in pool.map(job, jobs):
            data.extend(block)
            print('matched histories', len(data), '/', 540, flush=True)
    info = dict(parent=PIN['smooth93'], generator=digest(Path(__file__)), profile=PROFILE,
                amplitudes=AMPS, axes=[2, 3], signs=[-1, 1], tasks=TASKS, parts={})
    for part in ('train', 'val'):
        rows = [r for r in data if (r[0] < 40) == (part == 'train')]
        d = dict(zip(('g', 'k', 'b', 't', 'amp', 'h', 'y', 'drift'), map(np.stack, zip(*rows))))
        validate(d, part)
        path = OUT / (part + '.npz')
        with path.open('xb') as f:
            np.savez(f, **d)
        info['parts'][part] = dict(histories=len(rows), pairs=len(rows)*2,
                                   rollouts=len(rows)*4, sha256=digest(path),
                                   replay_drift_rad={task:dict(
                                       max=float(d['drift'][d['k']==k].max()),
                                       above_1e_minus_6=int((d['drift'][d['k']==k]>1e-6).sum()))
                                       for k,task in enumerate(TASKS)},
                                   histories_per_amp={str(k):v for k,v in Counter(d['amp']).items()})
    save(OUT / 'manifest.json', info)
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    main(parser.parse_args().workers)
