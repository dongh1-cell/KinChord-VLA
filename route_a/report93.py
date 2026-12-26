"""Audit completed study93 cohorts independently, keeping CPU and GPU data separate."""
import argparse
import json
from pathlib import Path
from statistics import mean

TASKS = ('brake', 'eight', 'push', 'drawer', 'wipe', 'insert')
SEEDS = (9301, 9302, 9303)
JERK = ('feedback_boundary', 'command_boundary', 'jerk40_boundary')


def read(path):
    return json.loads(path.read_bytes())


def means(rows, keys):
    return {k: mean(x[k] for x in rows) for k in keys}


def measure(rows):
    return dict(n=len(rows), success=sum(x['success'] for x in rows), **means(rows, JERK))


def select(rows, mode, tasks, weights):
    sample = [r for r in rows if r['mode'] == mode and r['task'] in tasks]
    expected = {(t, g, b) for t in tasks for g in range(40, 45) for b in range(4)}
    actual = {(r['task'], r['group'], r['branch']) for r in sample}
    if actual != expected or len(sample) != len(expected) or {r['weights'] for r in sample} != {weights}:
        raise ValueError(f'Unmatched {mode} on {tasks}')
    result = measure(sample)
    result['by_task'] = {t: measure([r for r in sample if r['task'] == t]) for t in tasks}
    if 'brake' in tasks:
        result['brake_arrival_mm'] = mean(r['arrival_mm'] for r in sample if r['task'] == 'brake')
    if len(tasks) == 1:
        result['blocks_mm'] = [mean(x) for x in zip(*(r['blocks_mm'] for r in sample), strict=True)]
    return result


def closed(root, prior):
    base, cmd, resp, hist = (read(root / (file + '.json')) for file in
                             ('base', 'command', 'response', 'history-partial'))
    pi, fair = base[0]['weights'], prior[0]['weights']
    series = dict(pi05_raw=select(base, 'raw', TASKS, pi),
                  pi05_servo=select(base, 'servo', TASKS, pi),
                  fair91_archived=select(prior, 'intact', TASKS, fair),
                  fair91_servo=select(cmd, 'servo', TASKS, fair),
                  command=select(cmd, 'command', TASKS, fair),
                  response=select(resp, 'response', TASKS, fair))
    per_task = {t: {m: select(base, m, [t], pi) for m in ('raw', 'reset24')}
                for t in ('brake', 'eight')}
    modes = ('raw', 'short24', 'teacher24', 'reset24')
    brake = {m: select(hist, m, ['brake'], fair) for m in modes}
    cpu = root / 'eight-cpu' / 'results.json'
    eight = None
    if cpu.is_file():
        rows = read(cpu)
        eight = {m: select(rows, m, ['eight'], fair) for m in modes}
    return dict(six=series, pi05_history=per_task, fair91_brake_gpu=brake, fair91_eight_cpu=eight,
                gpu_eight_excluded=sum(r['task'] == 'eight' for r in hist))


def physical(root):
    scores = {}
    hashes = set()
    for group in ('reference', 'augmented'):
        metrics = []
        for seed in SEEDS:
            folder = root if seed == SEEDS[0] else root / str(seed)
            run = read(folder / group / 'fit.json')
            if (run['seed'], run['full'], run['train'], run['val'], run['batch'],
                run['records'][-1]['epoch']) != (seed, group == 'augmented', 20160, 2520, 72, 8):
                raise ValueError(f'Unexpected physical budget: {folder}/{group}')
            hashes.add(tuple(run['train_sha']))
            metrics.append(run['records'][-1])
        scores[group] = dict(seeds=metrics, **means(metrics, ('velocity', 'acceleration', 'torque',
                                                            'contact_auc', 'contact_bce')))
    if len(hashes) != 1:
        raise ValueError('Training data changed between physical runs')
    return scores


def pilot(folder):
    held = read(folder / 'held.json')
    groups = {}
    for tag in ('original-plain', 'original-loss', 'smooth-plain', 'smooth-loss'):
        all_rows, seeds, teacher = [], [], []
        for seed in SEEDS:
            name = f'{tag}-{seed}'
            config = read(folder / (name + '.json'))
            if config['steps'] != 1800 or config['seed'] != seed:
                raise ValueError(name)
            rows = []
            for t in TASKS:
                batch = read(folder / (name + '-' + t + '-closed.json'))['rows']
                expected = {(t, g, b) for g in range(40, 45) for b in range(8)}
                if len(batch) != 40 or {(r['task'], r['g'], r['b']) for r in batch} != expected:
                    raise ValueError(f'{name} / {t}')
                rows.extend(batch)
            all_rows.extend(rows)
            seeds.append(measure(rows))
            teacher.append(held[name][config['tag']])
        groups[tag] = dict(closed=measure(all_rows), seeds=seeds,
                           teacher=means(teacher, teacher[0].keys()))
    return groups


def report(root, prior, recovery):
    return dict(p0=closed(root, read(prior)), data=read(root / 'data.json'),
                recovery=read(recovery)['statistics'], seeds=SEEDS, physics=physical(root),
                pilot=pilot(root / 'pilot'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('outputs/study93'))
    p.add_argument('--prior', type=Path, default=Path('outputs/fair91/val/results.json'))
    p.add_argument('--recovery', type=Path, default=Path('datasets/alicia_m_recovery93/manifest.json'))
    args = p.parse_args()
    result = report(**vars(args))
    out = args.root / 'summary.json'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(out)
