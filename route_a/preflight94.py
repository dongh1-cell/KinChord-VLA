"""Offline checks against pinned full-size weights, real paired windows and model shapes."""
import base64
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import flax.nnx as nnx
import jax
import mujoco
import numpy as np

from .assets import ROOT as MESH, LOCK
from .dataset93 import Windows93, directory
from .fair91 import FairJoint
from .inputs import TOKEN_FILE, DIGEST
from .kinchord import split
from .learn93 import SmoothJoint
from .motion_data import digest, write
from .pi05_baseline import Pi05Baseline
from .queue94 import TASKS, WINDOWS, SEED, EXTRA, PHYSICS, RECOVERY, profile, read, validation_keys
from .train88 import collate


def weights(root):
    params = Path('weights/pi05_base/params')
    index = root.parent / 'bundle/files_crc.json'
    items = read(index)['items']
    if len(items) != 20 or len({x['name'] for x in items}) != len(items):
        raise ValueError('Incomplete base checkpoint index')
    receipt = root / 'weights94.json'
    old = read(receipt) if receipt.exists() else {}
    files = []
    for item in items:
        key = item['name'].split('checkpoints/pi05_base/params/', 1)[1]
        p = params / key
        if not p.resolve().is_relative_to(params.resolve()) or p.stat().st_size != int(item['size']):
            raise ValueError(p)
        files.append([key, p.stat().st_size, p.stat().st_mtime_ns])
    source = digest(index)
    if old.get('source') != source or old.get('files') != files:
        import google_crc32c
        for row, (name, _, _) in zip(items, files, strict=True):
            h = google_crc32c.Checksum()
            with (params / name).open('rb') as f:
                for block in iter(lambda: f.read(4194304), b''):
                    h.update(block)
                    time.sleep(.015)
            if base64.b64encode(h.digest()).decode() != row['crc32c']:
                raise ValueError(name)
        write(receipt, dict(time=time.time(), files=files, source=source, metadata=digest(params/'_METADATA')))
    ref = read(root.parent / 'fair91/full/config.json')
    original = read(root.parent / 'pi05base01/full/config.json')
    base = digest(params / '_METADATA')
    if base != ref['base'] or base != original['base']:
        raise ValueError('Initial base changed')
    for path in (Path('route_a/kinchord.py'), Path('vendor/openpi/src/openpi/models/pi0.py')):
        if digest(path) != ref['source'][path.name] or digest(path) != original['source'][path.name]:
            raise ValueError(path)
    for path in (Path(PHYSICS), Path(PHYSICS).parent/'config.json'):
        if digest(path) != ref['inputs'][str(path.resolve())]:
            raise ValueError(path)
    for file, signature in read(LOCK).items():
        if digest(MESH / file) != signature:
            raise ValueError(file)
    if digest(TOKEN_FILE) != DIGEST or mujoco.__version__ != '2.3.7':
        raise ValueError('Unexpected tokenizer or MuJoCo version')
    return dict(base=base, bytes=sum(row[1] for row in files), files=len(files),
                physics=digest(Path(PHYSICS)), extra=digest(Path(EXTRA)), tokenizer=DIGEST)


def inspect_data(name, recovery=False):
    folder = directory(name)
    ds = Windows93('train', folder, name)
    val = Windows93('val', folder, name)
    if recovery:
        ds.add_recovery(Path(RECOVERY))
    if Counter(r['split'] for r in ds.rows.values()) != dict(train=1920, val=240, test=240):
        raise ValueError('Unexpected partition')
    files = read(folder / 'loads/index.json')['files']
    loads = (folder / 'loads', files)
    if not recovery:
        for k, r in ds.rows.items():
            if (digest(folder / 'episodes' / (k + '.npz')) != r['sha256'] or
                    digest(folder / 'loads' / (k + '.npz')) != r['load_sha256']):
                raise ValueError(k)
    else:
        for row in read(Path(RECOVERY) / 'manifest.json')['episodes']:
            for sub, field in [('episodes', 'sha256'), ('loads', 'load_sha256')]:
                p = Path(RECOVERY) / sub / (row['source_id'] + '.npz')
                if digest(p) != row[field]:
                    raise ValueError(p)
    orders = []
    for seed in range(SEED, SEED + 6):
        keys = ds.epoch(seed)
        if len(keys) != WINDOWS or sum(key.startswith('recover_') for key,t in keys) != (640 if recovery else 0):
            raise ValueError('Unexpected schedule size')
        for (a, t), (b, u) in zip(keys[::2], keys[1::2], strict=True):
            if a != b or u != t+12 or ds.rows[a.removeprefix('recover_')]['split'] != 'train':
                raise ValueError('Broken trajectory pairing')
        orders.append(hashlib.sha256(json.dumps(keys).encode()).hexdigest())
    val_keys = validation_keys(val.epoch(998), 240)
    if Counter(k.split('_')[0] for k,t in val_keys) != {t:40 for t in TASKS}:
        raise ValueError('Unbalanced sample validation')
    for task in TASKS:
        anchors = (24, 36) if recovery and task in ('brake', 'eight') else (60, 72)
        prefix = 'recover_' if anchors[0] == 24 else ''
        sample = [(prefix + task + '_00_' + branch, t) for branch in ('0', '4') for t in anchors]
        b = collate(ds, sample, None, loads, PHYSICS)
        if (b.actions.shape != (4,20,32) or np.any(b.motion) or np.any(b.actions[...,7:])
                or np.any(b.history[:,-1,23:29]) or not np.isfinite(b.history).all()):
            raise ValueError('Invalid inputs ' + task)
        decoded = ds.air.adapter('unused').decode(b.actions,b.history[:,-1,:6])
        np.testing.assert_allclose(decoded[::2,12:,:6],decoded[1::2,:8,:6],atol=3e-6)
    test_keys = [('brake_00_0', 24), ('brake_00_0', 36), ('insert_00_4', 60), ('insert_00_4', 72)]
    a = collate(ds, test_keys, None)
    b = collate(ds, test_keys, None, loads, PHYSICS)
    for x,y in zip(jax.tree.leaves((a.obs,a.actions,a.valid)),jax.tree.leaves((b.obs,b.actions,b.valid)),strict=True):
        np.testing.assert_array_equal(x,y)
    return dict(manifest=digest(folder/'manifest.json'), orders=orders, windows=WINDOWS,
                validation=hashlib.sha256(json.dumps(val_keys).encode()).hexdigest()), (a,b)


def inspect_model(letter, b):
    def create(k):
        if letter == 'A':
            return Pi05Baseline(k)
        if letter == 'B':
            return FairJoint(k, None, False, PHYSICS)
        return SmoothJoint(k, None, False, PHYSICS, EXTRA if letter == 'D' else None)
    key = jax.random.key(SEED)
    graph, params, frozen = split(nnx.eval_shape(create, key), 'full')
    def loss(p, batch):
        return nnx.merge(graph, p, frozen).loss(key, batch, torque_weight=.03)
    (value, metrics), grad = jax.eval_shape(jax.value_and_grad(loss,has_aux=True), params, b)
    size = sum(x.size for x in jax.tree.leaves(params))
    expected = 3353433872 if letter=='A' else 3398690516
    if letter=='D':
        expected += sum(x.size for n in ('extra','fuse') for x in jax.tree.leaves(params[n]))
    if (size != expected or value.shape != () or jax.tree.leaves(frozen) or
            sum(x.size for x in jax.tree.leaves(grad)) != size or
            ('shape_loss' in metrics) != (letter in 'CD') or ('contact' in metrics) != (letter == 'D')):
        raise ValueError('Unexpected trainable network ' + letter)
    return dict(parameters=size, metrics=sorted(metrics),
                bytes=sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(params)))


def main(root):
    if jax.default_backend()!='cpu':
        raise RuntimeError('Offline preflight requires CPU')
    checked = weights(root)
    print('Verified base weights and simulation assets', checked, flush=True)
    data, examples = {}, None
    for kind in ('feedback92','smooth93','recovery93'):
        data[kind], batches = inspect_data('smooth93' if kind=='recovery93' else kind, kind=='recovery93')
        if kind=='feedback92':
            examples = batches
        print('Verified',kind,flush=True)
    if data['feedback92']['validation'] != data['smooth93']['validation']:
        raise ValueError('Unmatched validation sequence')
    models = {}
    for k in 'ABCD':
        models[k] = inspect_model(k, examples[int(k!='A')])
        print(k,models[k], flush=True)
    versions = {n: importlib.metadata.version(n) for n in ('jax','jaxlib','flax','mujoco','optax','numpy')}
    write(root/'preflight.json',dict(weights=checked, data=data, models=models, versions=versions,
          archives=read(root/'staged.json')['archives'], plans={str(n):{k:profile(k,n) for k in 'ABCDEF'}
          for n in (3,4)}, time=time.time(), backend='cpu'))
    print('OFFLINE_READY', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
