"""Evaluate one immutable checkpoint on one fixed cut per unseen episode."""
import argparse
import hashlib
import json
from pathlib import Path
import flax.serialization as ser
import jax
import jax.numpy as j
import numpy as np
from .dynamics import Dynamics,prepare
from .dyn_train import SEED,windows,save

NAMES = ('random','coupled','brake','payload','push','delay','precision')


def restore(path):
    """Weights only. encoder and decoder are individually usable Linen parameter trees."""
    p = ser.msgpack_restore(path.read_bytes())
    if set(p)!={'encoder','decoder','mask_head'}:
        raise ValueError('unexpected checkpoint')
    return p


def evaluate(root,out,split):
    cfg = json.loads((out/'config.json').read_text())
    manifest = (root/'manifest.json').read_bytes()
    if cfg['manifest']!=hashlib.sha256(manifest).hexdigest():
        raise ValueError('different dataset')
    path = out/'best.msgpack'
    p = restore(path)
    model = Dynamics()

    @jax.jit
    def predict(weights,rows,loads,shift):
        x = prepare(rows,j.zeros((len(rows),32,6),bool),j.full((len(rows),),loads))
        x = x._replace(nodes=j.roll(x.nodes,shift,0),edges=j.roll(x.edges,shift,0))
        y,_ = model.apply({'params':weights},x)
        return {k:v for k,v in y.items() if k!='reconstruct'}

    records = {}
    rng = np.random.default_rng(SEED+(1000 if split=='val' else 2000))
    for r in json.loads(manifest)['shards']:
        if r['split']!=split:
            continue
        file = root/f"{r['id']:04}.npz"
        if hashlib.sha256(file.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError(file)
        with np.load(file,allow_pickle=False) as f:
            x = windows(f['data'],np.arange(200),rng.integers(0,148,200),1)[0]
            kinds = f['meta'][:,1]
        target = dict(velocity=np.diff(x[:,33:,:6],axis=1)*20,torque=x[:,33:53,12:18],
                      xyz=x[:,34:,18:21],error=x[:,33:53,6:12]-x[:,34:,:6])
        hold = dict(velocity=(x[:,33:34,:6]-x[:,32:33,:6])*20,torque=x[:,32:33,12:18],
                    xyz=x[:,33:34,18:21],error=x[:,32:33,6:12]-x[:,33:34,:6])
        for name,loads,shift in [('hold',True,0),('full',True,0),('no_load',False,0),('shift_history',True,73)]:
            pred = hold if name=='hold' else jax.device_get(predict(p,x,loads,shift))
            for k,task in enumerate((*NAMES,'all')):
                mask = kinds==k if task!='all' else np.ones(200,bool)
                rec = records.setdefault(name,{}).setdefault(task,dict(n=0,tp=0,fp=0,fn=0))
                rec['n'] += int(mask.sum())
                for field,y in target.items():
                    err = np.abs((pred[field]-y)[mask]).mean(-1)
                    for suffix,val in [('',err.mean(1)),('_first',err[:,0]),('_last',err[:,-1])]:
                        key = field+suffix
                        rec[key] = rec.get(key,0.)+float(val.sum())
                if name!='hold':
                    hit = pred['contact'][mask,:,0]>0
                    label = x[mask,33:53,22]>0
                    rec['tp'] += int(np.sum(hit&label))
                    rec['fp'] += int(np.sum(hit&~label))
                    rec['fn'] += int(np.sum(~hit&label))
    for scenarios in records.values():
        for rec in scenarios.values():
            for key in set(rec)-{'n','tp','fp','fn'}:
                rec[key] /= rec['n']
    result = dict(split=split,weights=hashlib.sha256(path.read_bytes()).hexdigest(),metrics=records)
    save(out/f'{split}-{result["weights"][:12]}.json',json.dumps(result,indent=2,allow_nan=False).encode())
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--split',choices=['val','test'],default='val')
    print(evaluate(**vars(cli.parse_args()))['metrics']['full']['all'])
