"""Linux supervisor for an explicitly launched, private serial queue."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zipfile import ZipFile

from .queue94 import command, profile, finished, read
from .report94 import report, sha, store

GIB = 2**30
RESERVE = 64 * GIB


class Yielded(RuntimeError):
    pass


def event(root, stage, **details):
    record = dict(time=datetime.now().astimezone().isoformat(), stage=stage, **details)
    line = json.dumps(record)
    print(line, flush=True)
    with (root/'events.jsonl').open('a') as f:
        f.write(line+'\n')
    store(root/'state.json', record)


def smi(query):
    try:
        result = subprocess.run(['nvidia-smi', '--query-'+query, '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=6, check=True)
    except (OSError, subprocess.SubprocessError) as e:
        raise Yielded('GPU query failed') from e
    if result.stderr.strip():
        raise Yielded(result.stderr.strip()[:200])
    return [[s.strip() for s in line.split(',')] for line in result.stdout.splitlines() if line.strip()]


def cards_ready(n, own=None):
    rows = smi('gpu=index,uuid,name,memory.free,utilization.gpu')
    if any(len(r)!=5 or not r[1].startswith('GPU-') for r in rows):
        raise Yielded('GPU driver error: ' + str(rows)[:210])
    if len(rows)<n or len({r[1] for r in rows})!=len(rows):
        raise Yielded('Unexpected GPU inventory')
    selected = rows[:n]
    for i,(idx,uid,name,free,util) in enumerate(selected):
        if (idx != str(i) or '4090' not in name or not free.isdigit() or not util.isdigit()
                or (own is None and (int(free)<45500 or int(util)>=10))):
            raise Yielded('Failed device or busy GPU')
    for row in smi('compute-apps=gpu_uuid,pid'):
        if len(row)!=2 or row[1]!=str(own) or own is None:
            raise Yielded('Foreign GPU activity or unknown process')
    return [r[1] for r in selected]


def reserve(root, job, stage, model_bytes):
    if any(p.exists() for p in (root/'STOP',job/'STOP',job/'full/STOP',job/stage/'STOP')):
        raise Yielded('STOP requested')
    free = shutil.disk_usage(root).free
    if free < RESERVE:
        raise Yielded('Disk reserve')
    if stage == 'train':
        existing = sum((job/'full'/name).stat().st_size for name in
                       ('midpoint94.zip','midpoint94.tmp','best.tmp') if (job/'full'/name).is_file())
        # At peak one optimizer snapshot (3x) and the final parameters (1x) coexist.
        if free + existing < RESERVE + 4*model_bytes + GIB:
            raise Yielded('Insufficient checkpoint space above the 64 GiB reserve')
    elif free < RESERVE + GIB:
        raise Yielded('Insufficient evaluation space')
    available = int(next(s for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:')).split()[1])*1024
    if available < (80 if stage=='train' else 32)*GIB:
        raise Yielded('Insufficient host memory')


def guard(root, job, stage, cards, args, log, size=0):
    reserve(root, job, stage, size)
    ids = cards_ready(cards)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(ids[:1] if stage in ('val','test') else ids),
               JAX_PLATFORMS='cuda', MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID='0',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='.82',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    cmd = ['nice','-n','12','ionice','-c','3',sys.executable,'-Bu',*args]
    with log.open('a') as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            event(root,'RUNNING',group=job.name,action=stage,pid=proc.pid,log=str(log))
            while proc.poll() is None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    if (root/'STOP').exists() or (job/'STOP').exists() or (job/stage/'STOP').exists() or (job/'full/STOP').exists():
                        raise Yielded('STOP requested')
                    if shutil.disk_usage(root).free < RESERVE:
                        raise Yielded('Disk reserve')
                    if cards_ready(cards, proc.pid)!=ids:
                        raise Yielded('GPU inventory changed')
            if proc.returncode:
                raise RuntimeError(f'{stage} exited {proc.returncode}, see {log}')
        finally:
            # Only this direct Popen child can be signalled here.
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


GPU_CHECK = """
import jax
import jax.numpy as jnp
import numpy as np
import sys
n = int(sys.argv[1])
if jax.default_backend()!='gpu' or len(jax.devices())!=n:
    raise RuntimeError('CUDA device count')
def test(x):
    return jax.lax.psum(x @ x, 'cards')
out = jax.pmap(test,axis_name='cards')(jnp.ones((n,32,32))).block_until_ready()
np.testing.assert_array_equal(np.asarray(out), np.full((n,32,32),32*n))
print('CUDA_COLLECTIVE_OK', n, flush=True)
"""


def run(root, cards, letters, probe):
    receipt = read(root/'preflight.json')
    if receipt['archives'] != read(root/'staged.json')['archives']:
        raise RuntimeError('Re-run preflight on this build')
    run = root / ('run'+str(cards))
    run.mkdir(exist_ok=True)
    settings = {k:profile(k,cards) for k in 'ABCDEF'}
    if settings!=receipt['plans'][str(cards)]:
        raise RuntimeError('Different plans')
    identity = dict(version=1, cards=cards, settings=settings, archives=receipt['archives'],
                    weights=receipt['weights'], versions=receipt['versions'])
    if (run/'identity.json').exists() and read(run/'identity.json')!=identity:
        raise RuntimeError('Changed training identity')
    guard(root,run,'probe',cards,['-c',GPU_CHECK,str(cards)],run/'probe.log')
    if probe:
        event(root,'GPU_READY',cards=cards)
        return
    store(run/'identity.json',identity)
    for letter in letters:
        job = run / letter
        job.mkdir(exist_ok=True)
        options = settings[letter]
        train = job/'full'
        if not finished(train,options):
            size = receipt['models'][letter if letter in 'ABC' else 'D']['bytes']
            guard(root,job,'train',cards,['-m',*command(letter,job,cards)],job/'train.log',size)
            if not finished(train,options):
                raise Yielded('Interrupted training')
        for stage in ('val','test'):
            if not (job/stage/'results.json').is_file():
                guard(root,job,stage,cards,['-m',*command(letter,job,cards,stage=stage)],job/(stage+'.log'))
        weights = sha(train/'best.zip')
        result = report(run,letter,options,weights)
        event(root,'VERIFIED',group=letter,val=result['val']['all']['success'],
              test=result['test']['all']['success'],weights=weights)
        # This private transient midpoint is released only after both full evaluations
        # matched the fixed endpoint. Retain the trained weights, logs and all rollouts.
        midpoint = train/'midpoint94.zip'
        if midpoint.is_file():
            if midpoint.is_symlink() or midpoint.resolve().parent != run.resolve()/letter/'full':
                raise ValueError('Unexpected temporary checkpoint path')
            with ZipFile(midpoint) as z:
                if int(z.comment) != options['steps']//2:
                    raise ValueError('Unrecognized midpoint')
            midpoint.unlink()
    event(root,'DONE',groups=letters,cards=cards)


def stop(signum, frame):
    raise Yielded('Interrupted by signal ' + str(signum))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('cards',type=int,choices=(3,4))
    p.add_argument('letters',choices=['ABC','DEF','A','B','C','D','E','F'])
    p.add_argument('--probe',action='store_true')
    a = p.parse_args()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        run(**vars(a))
    except Yielded as exc:
        event(a.root,'YIELDED',reason=str(exc))
        raise SystemExit(4)
    except Exception as exc:
        event(a.root,'FAILED',reason=str(exc))
        raise
