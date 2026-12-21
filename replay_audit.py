"""Recompute command discontinuity diagnostics from Alicia-M zero-prefix replays."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def diagnose(actions, stride, dt=0.05):
    # Every kth difference spans k transitions. Count a crossing if any is
    # between action chunks. Use all commands including the last partial chunk.
    u = np.asarray(actions, dtype=float)[:, :6]
    assert np.isfinite(u).all() and len(u) >= 2 * stride
    result = {}
    for k, name in [(1, 'step_rad'), (3, 'jerk_rad_s3')]:
        x = np.linalg.norm(np.diff(u, n=k, axis=0), axis=1)
        if k == 3:
            x /= dt**3
        end = np.arange(k, len(u))
        crossing = end // stride != (end-k) // stride
        b, i = np.median(x[crossing]), np.median(x[~crossing])
        result[name] = dict(boundary=float(b), interior=float(i), ratio=float(b/i),
                            peak_cross=bool(crossing[x.argmax()]), fraction=float(crossing.mean()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE/"datasets/replay")
    root = parser.parse_args().root
    if not (root/"handoff").is_dir() or not (root/"bounded-matrix").is_dir():
        raise FileNotFoundError("Expected handoff and bounded-matrix directories under --root")
    receipts = {f.parent.parent.name + '/' + f.parent.name: read(f)
                for f in sorted((root/'bounded-matrix').glob('*/*/receipt.json'))}
    runs = {}
    for key in ['peak_gpu_mib', 'train_wall_s', 'total_wall_s']:
        vals = [r[key] for r in receipts.values()]
        runs[key] = [min(vals), float(np.median(vals)), max(vals)]
    rows = []
    for f in sorted((root/'handoff').glob('*/*/*.json')):
        if f.parent.name not in ('T0','V1') or not f.parent.parent.name.isdigit():
            continue
        data = read(f)
        sample = data['rows']['0']
        key = f"{data['meta']['seed']}/{data['meta']['arm']}"
        ev = receipts[key]['closed_loop_eval']
        stride = ev['exec_steps']
        assert stride == 12
        ref = next(v for v in ev['per_episode'] if v['seed'] == data['scene'])
        assert ref['success'] == sample['final']['success']
        a = [p['action'] for p in sample['trace']]
        assert len(a) == ref['steps']
        # Joint ctrlrange from pick_place_env.py, excluding the gripper.
        u = np.asarray(a)[:, :6]
        clipped = np.clip(u, [-2.7475,-3.14,-3.14,-2.79,-1.57,-2.791],
                          [2.7475,0,0,2.79,1.57,2.791])
        j = np.linalg.norm(np.diff(clipped,n=3,axis=0),axis=1)/0.05**3
        phase = np.arange(3,len(u)) % stride
        rows.append(dict(key=key, scene=data['scene'], role=data['role'], success=ref['success'],
                         clip_count=int((u!=clipped).sum()),
                         postclip_jerk=diagnose(clipped,stride)['jerk_rad_s3'],
                         phase=[float(np.median(j[phase==i])) for i in range(stride)],
                         length=len(a), **diagnose(a, stride)))
    assert len(rows) == 124 and len(receipts) == 12
    stats = {}
    for label, group in [('all', rows), ('both_success', [r for r in rows if r['role']=='control']),
                         ('T0', [r for r in rows if r['key'].endswith('T0')]),
                         ('V1', [r for r in rows if r['key'].endswith('V1')])]:
        if label == 'both_success':
            assert len(group) == 62 and all(r['success'] for r in group)
        info = dict(n=len(group), clip_count=sum(r['clip_count'] for r in group),
                    phase=np.median([r['phase'] for r in group],axis=0).round(2).tolist())
        for metric in ['step_rad','jerk_rad_s3','postclip_jerk']:
            vals = [r[metric] for r in group]
            info[metric] = {k:float(np.median([v[k] for v in vals]))
                            for k in ['boundary','interior','ratio','fraction']}
            info[metric].update(peak_cross=sum(v['peak_cross'] for v in vals),
                                larger=sum(v['ratio']>1 for v in vals))
        stats[label] = info
    result = dict(receipts_min_median_max=runs, metrics=stats)
    print(json.dumps(result, indent=2))
    (HERE/'replay_metrics.json').write_text(json.dumps(dict(**result, episodes=rows),
        indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
