"""Evaluate frozen checkpoints and differentiate a trial auxiliary loss, with no optimizer."""
import csv
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from route_a.dyn_eval import restore
from scripts.encoder_eval.infer import predict, WEIGHTS
from pack97 import check, digest, save, PIN
from generate import OUT, validate
from differential import change, delta_loss, train_scales


def load(part, meta):
    path = OUT / (part + '.npz')
    check(digest(path) == meta['parts'][part]['sha256'], part)
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    validate(d, part)
    return d


def forward(params, h, u):
    # A full quartet is kept together, including at batch boundaries.
    flat = jnp.repeat(h, 4, axis=0)
    prediction, z = predict(params, flat, u.reshape(-1, 20, 6),
                            flat[:, -2:-1, 6:12], jnp.int32(0))
    return prediction[..., :12].reshape(len(h), 2, 2, 20, 12), z.reshape(len(h), 4, 7, 512)


def compute(params, d):
    response = []
    for i in range(0, len(d['h']), 8):
        if (OUT / 'STOP').exists():
            raise InterruptedError
        ix = slice(i, i+8)
        pred, tokens = jax.device_get(forward(params, d['h'][ix], d['y'][ix, ..., :6]))
        check((tokens[:, :1] == tokens).all(), 'history mismatch')
        check(np.isfinite(pred).all(), 'nonfinite predictions')
        response.append(pred)
    return np.concatenate(response)


@jax.jit
def gradient_check(p, h, y, scale):
    def objective(weights):
        response, _ = forward(weights, h, y[..., :6])
        return delta_loss(response, y[..., 6:18], scale)
    value, grad = jax.value_and_grad(objective)(p)
    norms = {k: jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2)
                             for x in jax.tree.leaves(v))) for k, v in grad.items()}
    return dict(loss=value, **norms)


def measure(d, label, response, scale):
    true_y = d['y'][..., 6:18]
    truth, pred = (np.asarray(change(jnp.asarray(a)), dtype='d') for a in (true_y, response))
    # Confirm channel indexing independently of the JAX loss.
    for a, j in enumerate((2, 1)):
        for c, channel in enumerate((j, j+6)):
            np.testing.assert_array_equal(truth[:, a, :, c],
                true_y[:, a, 1, :5, channel] - true_y[:, a, 0, :5, channel])
    stats = []
    for group in ['all', *range(40, 45)]:
        ix = np.ones(len(truth), bool) if group == 'all' else d['g'] == group
        for i, axis in enumerate(('J2_J3', 'J3_J2')):
            for c, field in enumerate(('velocity', 'torque')):
                y = truth[ix, i, :, c]
                x = pred[ix, i, :, c]
                null = float(np.mean(abs(y)))
                mae = float(np.mean(abs(x-y)))
                # Projection of signed predictions on the measured effect vector.
                projection = float((x*y).sum() / (y*y).sum())
                stats.append(dict(model=label, group=group, direction=axis, field=field,
                                  pairs=len(y), null_mae=null, mae=mae,
                                  improvement_over_null=1-mae/null, projection=projection,
                                  abs_ratio=float(abs(x).mean()/null)))
    value = float(delta_loss(jnp.asarray(response), jnp.asarray(true_y), jnp.asarray(scale)))
    return stats, value


def main():
    check(jax.default_backend() == 'cpu', 'CPU only')
    meta = json.loads((OUT/'manifest.json').read_bytes())
    check(meta['generator'] == digest(Path(__file__).with_name('generate.py')), 'changed generator')
    check(meta['parent'] == PIN['smooth93'], 'changed source')
    train, val = (load(p, meta) for p in ('train', 'val'))
    check(not {h.tobytes() for h in train['h']}.intersection(h.tobytes() for h in val['h']), 'leak')
    scale = train_scales(train)
    rows, value = measure(val, 'zero', np.zeros_like(val['y'][..., 6:18]), scale)
    report = dict(backend=jax.default_backend(), training=False, train_scales=scale.tolist(),
                  gradients={}, validation_loss={'zero':value}, weights=WEIGHTS,
                  group_overlap=0, history_overlap=0, script_hashes={})
    for name, (path, expected) in WEIGHTS.items():
        check(digest(Path(path)) == expected, name)
        params = jax.device_put(restore(Path(path)))
        print('evaluating', name, flush=True)
        predictions = compute(params, val)
        stats, value = measure(val, name, predictions, scale)
        rows.extend(stats)
        report['validation_loss'][name] = value
        # One paired training history per task. Never take an optimizer step.
        ix = np.array([np.flatnonzero(train['k'] == k)[0] for k in range(6)])
        grad = gradient_check(params, train['h'][ix], train['y'][ix], scale)
        norms = {k:float(v) for k,v in jax.device_get(grad).items()}
        check(all(np.isfinite(x) for x in norms.values()) and norms['mask_head']==0 and
              min(norms['loss'], norms['encoder'], norms['decoder'])>0, 'gradients')
        report['gradients'][name] = norms
        check(digest(Path(path)) == expected, 'weight changed')
        print(name, value, norms, flush=True)
    for f in sorted(Path(__file__).parent.glob('*.py')):
        if not f.name.startswith('.'):
            report['script_hashes'][f.name] = digest(f)
    with (OUT/'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report['scores_sha256'] = digest(OUT/'scores.csv')
    report['manifest_sha256'] = digest(OUT/'manifest.json')
    save(OUT/'result.json', report)
    print('PASS', flush=True)


if __name__ == '__main__':
    main()
