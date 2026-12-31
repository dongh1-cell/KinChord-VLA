"""Standard-library verification of published or locally regenerated results."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

CODE = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    result, meta, ref = map(read, ('result.json', 'manifest.json', 'reference.json'))
    require(sha(folder / 'manifest.json') == result['manifest_sha256'] == ref['manifest_sha256'], 'manifest')
    require(sha(folder / 'scores.csv') == result['scores_sha256'], 'table')
    require(sha(CODE / 'generate.py') == meta['generator'], 'generator')
    require(sha(CODE / 'reference.py') == ref['script_sha256'], 'reference')
    for name, h in result['script_hashes'].items():
        require(sha(CODE / name) == h, name)
    for split, n in (('train', 480), ('val', 60)):
        p = meta['parts'][split]
        require((p['histories'], p['pairs'], p['rollouts']) == (n, n*2, n*4), split)
        require(p['histories_per_amp'] == {'0.004':n//2, '0.008':n//2}, split)
        path = folder / (split + '.npz')
        if path.is_file():
            require(sha(path) == p['sha256'], path)
    require(not result['training'] and not result['history_overlap'] and not result['group_overlap'], 'split')
    for net in ('old', 'new'):
        grad = result['gradients'][net]
        require(grad['mask_head'] == 0 and all(math.isfinite(grad[k]) and grad[k] > 0
                for k in ('loss', 'encoder', 'decoder')), 'gradient')
    with (folder / 'scores.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f)) + ref['rows']
    scores = {(r['model'], str(r['group']), r['direction'], r['field']): r for r in rows}
    require(len(rows) == len(scores) == 96, 'coverage')
    for arm in ('zero', 'old', 'new', 'train_mean'):
        for d in ('J2_J3', 'J3_J2'):
            for field in ('velocity', 'torque'):
                main = scores[arm, 'all', d, field]
                sub = [scores[arm, str(g), d, field] for g in range(40, 45)]
                require(int(main['pairs']) == 60 and all(int(s['pairs']) == 12 for s in sub), 'pairs')
                require(math.isclose(statistics.fmean(float(s['mae']) for s in sub),
                                     float(main['mae']), abs_tol=1e-9), 'layout average')
                for r in [main, *sub]:
                    null = float(scores['zero', str(r['group']), d, field]['mae'])
                    require(math.isclose(null, float(r['null_mae']), abs_tol=1e-9), 'null')
                    require(math.isclose(1 - float(r['mae'])/null,
                                         float(r['improvement_over_null']), abs_tol=1e-9), 'effect')
    push = read('push_audit.json')
    require(len({r['id'] for r in push}) == len(push) == 90, 'push coverage')
    for split, train in [('train', True), ('val', False)]:
        vals = [r['max_angle_rad'] for r in push if (int(r['id'].split('_')[1])<40) == train]
        require(math.isclose(max(vals), meta['parts'][split]['replay_drift_rad']['push']['max'],
                             abs_tol=1e-12), 'push replay')
    print('PASS: 96 score rows, 90 push prefixes, both gradient checks and split counts.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else CODE.parents[1]/'docs/results/coupling_eval')
