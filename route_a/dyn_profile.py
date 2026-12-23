"""Corpus health and a parameter-free reference on the exact validation cuts."""
from pathlib import Path
import sys
import json
import numpy as np
from .dyn_data import KINDS,PLAN


def profile(root):
    rng = np.random.default_rng(10031)
    records = []
    for i in range(18,500,20):
        with np.load(root/f'{i:04}.npz') as f:
            a = f['data']
        x = a[np.arange(200)[:,None],rng.integers(0,148,200)[:,None]+np.arange(54)]
        v = np.diff(x[:,32:,:6],axis=1)*20
        tau = x[:,32:53,12:18]
        records.append(np.stack([PLAN,(a[:,:,22].sum(1)>0),a[:,:,22].sum(1),
                                 np.abs(v[:,1:]).mean((1,2)),np.abs(v[:,1:]-v[:,:1]).mean((1,2)),
                                 np.abs(tau[:,1:]).mean((1,2)),np.abs(tau[:,1:]-tau[:,:1]).mean((1,2)),
                                 np.abs(x[:,33:53,6:12]-x[:,34:,:6]).mean((1,2)),
                                 np.abs(x[:,34:,18:21]-x[:,33:34,18:21]).mean((1,2))],1))
    data = np.concatenate(records)
    output = {}
    for i,k in enumerate((*KINDS,'all')):
        d = data if k=='all' else data[data[:,0]==i]
        output[k] = dict(n=len(d),**dict(zip(
            ['contact_episode_rate','contact_intervals_per_episode','zero_v','hold_v','zero_tau',
             'hold_tau','zero_error','hold_xyz'],d[:,1:].mean(0).tolist(),strict=True)))
    return output


if __name__=='__main__':
    root = Path(sys.argv[1])
    result = profile(root)
    (root.parent/'val_reference.json').write_text(json.dumps(result,indent=2))
    print(result['all'])
