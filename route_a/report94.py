"""Compare complete paired rollouts at the fixed training endpoint."""
from pathlib import Path
from statistics import mean
import math
import json
import hashlib

from .queue94 import TASKS, SEED, read

JERK = ('feedback_boundary', 'command_boundary', 'jerk40_boundary')
EXTRA = ('arrival_mm', 'settle_ms', 'overshoot_mm', 'disengaged', 'goal_mm', 'rmse_mm',
         'jam', 'coverage', 'actual_torque_mae_nm', 'actual_velocity_mae',
         'acceleration_mae', 'contact_brier')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def store(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def cohort(root, part, settings, weights):
    d = root / part
    p = read(d / 'protocol.json')
    expected = dict(mode='intact', rollout_seed=SEED, partition=part, paired_noise=True,
                    weights=weights, dataset=settings['dataset'], config=sha(root/'full/config.json'),
                    evaluator=sha(Path('route_a/evaluate88.py')), mujoco='2.3.7')
    if any(p.get(k) != v for k,v in expected.items()):
        raise ValueError('Invalid evaluation protocol: ' + str(d))
    start = {'val': 40, 'test': 45}[part]
    wanted = {f'{t}_{g}_{b}' for t in TASKS for g in range(start, start+5) for b in range(8)}
    rows = read(d / 'results.json')
    if len(rows) != 240 or {r['id'] for r in rows} != wanted:
        raise ValueError('Missing or duplicated rollout')
    for r in rows:
        if (r['id'] != f"{r['task']}_{r['group']}_{r['branch']}" or r['mode'] != 'intact'
                or r['weights'] != weights or r['rollout_seed'] != SEED or r['step'] != settings['steps']
                or not isinstance(r['success'],bool)
                or not all(math.isfinite(r[k]) for k in JERK)
                or not (d / (r['id']+'.npz')).is_file()):
            raise ValueError(r['id'])
    return {r['id']: r for r in rows}


def summary(rows):
    keys = list(JERK) + ['clipped'] + [k for k in EXTRA if all(k in r for r in rows)]
    return dict(n=len(rows), success=sum(r['success'] for r in rows),
                means={k:mean(r[k] for r in rows) for k in keys})


def compare(ref, new):
    if ref.keys() != new.keys():
        raise ValueError('Scene mismatch')
    common = [k for k in ref if ref[k]['success'] and new[k]['success']]
    def diff(names):
        return {m:mean(new[k][m]-ref[k][m] for k in names) for m in JERK} if names else None
    wins = sum(not ref[k]['success'] and new[k]['success'] for k in ref)
    losses = sum(ref[k]['success'] and not new[k]['success'] for k in ref)
    return dict(gained=wins, lost=losses, delta_pp=100*(wins-losses)/len(ref),
                delta_all=diff(ref), common_success=len(common), delta_common=diff(common))


def report(run, letter, options, weights):
    out = run / letter
    previous = {'B':'A', 'C':'B', 'D':'C', 'E':'D', 'F':'E'}.get(letter)
    result = dict(group=letter, weights=weights, step=options['steps'], seed=SEED)
    for part in ('val','test'):
        rows = cohort(out, part, options, weights)
        sets = dict(all=rows, **{t:{k:v for k,v in rows.items() if v['task']==t} for t in TASKS})
        entry = {k:summary(list(v.values())) for k,v in sets.items()}
        entry['both_loads_succeeded'] = sum(r['branch']<4 and r['success'] and
            rows[f"{r['task']}_{r['group']}_{r['branch']+4}"]['success'] for r in rows.values())
        for tag in sorted({previous, 'A'} - {letter, None}):
            target = run / tag
            if not (target / 'summary.json').exists():
                continue
            old = read(target / 'summary.json')
            if old['step']!=options['steps'] or old['seed']!=SEED:
                raise ValueError('Mismatched reference')
            ref = cohort(target,part,read(target/'full/config.json'),old['weights'])
            entry['vs_'+tag] = {name:compare({k:ref[k] for k in subset},subset)
                                for name,subset in sets.items()}
        result[part] = entry
    store(out/'summary.json', result)
    return result
