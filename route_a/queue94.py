"""Fixed-budget comparisons for study94. Planning and smoke tests need no GPU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

TASKS = ('eight', 'brake', 'push', 'drawer', 'wipe', 'insert')
VARIANTS = dict(A='pi05', B='fair91', C='trajectory', D='dynamics',
                E='smooth_demonstrations', F='recovery')
SEED = 8801
EPOCHS = 6
WINDOWS = 1920 * 12
PHYSICS = 'pretrained/physics01/best.msgpack'
EXTRA = 'outputs/study93/augmented/best.msgpack'
RECOVERY = 'datasets/alicia_m_recovery93'


def validation_keys(keys, n):
    """Balance sampled validation across tasks without splitting adjacent anchors."""
    if n % 2 or n < 2 or n > len(keys):
        raise ValueError('Invalid validation sample count')
    pairs = defaultdict(list)
    for a, b in zip(keys[::2], keys[1::2], strict=True):
        if a[0] != b[0] or b[1] - a[1] != 12:
            raise ValueError('Broken validation pair')
        pairs[a[0].split('_')[0]].append((a, b))
    if set(pairs) != set(TASKS):
        raise ValueError('Incomplete validation task list')
    return [k for i in range(n // 2) for k in pairs[TASKS[i % 6]][i // 6]]


def profile(letter, cards=4, tiny=False):
    if letter not in VARIANTS or cards not in (3, 4):
        raise ValueError('Unknown configuration')
    batch = 4 if cards == 4 else 6
    steps = 2 if tiny else WINDOWS * EPOCHS // batch
    kind = 'smooth93' if letter in 'EF' else 'feedback92'
    options = dict(scope='full', seed=SEED, steps=steps, batch=batch, lr=1e-5,
                   every=1 if tiny else WINDOWS // batch, eval_batches=1 if tiny else 240 // batch,
                   resume_every=steps // 2, dataset=kind, windows93=True, fixed_final94=True)
    if tiny:
        options['tiny'] = True
    else:
        options['cards94'] = cards
    if letter == 'A':
        options['pi05_base'] = True
    else:
        options.update(fair_joint32=True, loads='datasets/alicia_m_' + kind + '/loads',
                       physics='tiny' if tiny else PHYSICS, torque_weight=.03)
    if letter in 'CDEF':
        options['shape93'] = True
    if letter in 'DEF':
        options['physics93'] = EXTRA
    if letter == 'F':
        options['recovery93'] = RECOVERY
    return options


def command(letter, directory, cards, tiny=False, stage='train'):
    train = directory / 'full'
    if stage in ('val', 'test'):
        return ['route_a.evaluate88', str(train), str(directory / stage), '--partition', stage,
                '--rollout-seed', str(SEED), '--limit', '2' if tiny else '40']
    if stage != 'train':
        raise ValueError(stage)
    args = ['route_a.train88', str(train)]
    for key, value in profile(letter, cards, tiny).items():
        args.append('--' + key.replace('_', '-'))
        if value is not True:
            args.append(str(value))
    return args


def read(path):
    return json.loads(path.read_bytes())


def finished(directory, settings):
    if not (directory / 'status.json').exists():
        return False
    cfg = read(directory / 'config.json')
    if any(cfg.get(k) != v for k, v in settings.items()):
        raise ValueError('Training configuration changed')
    status = read(directory / 'status.json')
    if status['stage'] != 'DONE':
        return False
    best = read(directory / 'best.json')
    if (status['step'] != settings['steps'] or best['step'] != settings['steps']
            or best.get('selection') != 'fixed_final' or not (directory / 'best.zip').is_file()):
        raise ValueError('Incomplete endpoint')
    return True


def smoke(root, letters, cards):
    for letter in letters:
        directory = root / letter
        options = profile(letter, cards, True)
        for stage in ('train', 'val'):
            if stage == 'train' and finished(directory / 'full', options):
                continue
            args = command(letter, directory, cards, True, stage)
            print('SMOKE', letter, *args, flush=True)
            subprocess.run([sys.executable, '-Bu', '-m', *args], check=True)
        if not finished(directory / 'full', options):
            raise ValueError(letter)
        rows = read(directory / 'val/results.json')
        if (len(rows) != 12 or {r['task'] for r in rows} != set(TASKS)
                or any(r['step'] != 2 or r['rollout_seed'] != SEED for r in rows)):
            raise ValueError('Incomplete smoke evaluation')
        print('SMOKE_OK', letter, len(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['plan', 'smoke'])
    p.add_argument('--cards', type=int, choices=[3, 4], default=4)
    p.add_argument('--groups', default='ABC', choices=[*VARIANTS, 'ABC', 'DEF', 'ABCDEF'])
    p.add_argument('--root', type=Path, default=Path('outputs/tune94/tiny'))
    a = p.parse_args()
    if a.mode == 'plan':
        print(json.dumps({k: profile(k, a.cards) for k in a.groups}, indent=2))
    else:
        smoke(a.root, a.groups, a.cards)
