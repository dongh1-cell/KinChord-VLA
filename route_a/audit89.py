"""CPU-only preflight for the matched 9A/9B multimodal data."""
import json
from pathlib import Path
import sys
import numpy as np
from .motion_data import digest
from .six9 import Six
from .joint89 import history
from .eval9 import W
from .build9a import ANCHORS


def audit(root):
    files = json.loads((root/'index.json').read_bytes())['files']
    ids = set()
    for split in ('train','val','test'):
        ds = Six(split)
        n = 0
        for key,row in ds.rows.items():
            if row['split']!=split:
                continue
            branch = ds.air if key in ds.air.rows else ds.contact
            data = branch.episode(key)
            f = root/(key+'.npz')
            if digest(f)!=files[f.name] or key in ids:
                raise ValueError(key)
            ids.add(key)
            with np.load(f,allow_pickle=False) as src:
                tau,mass = src['interval_nm'],src['dynamics'][...,0]
                if str(src['parent'])!=row['sha256'] or tau.shape!=(90,6) or not np.isfinite(tau).all():
                    raise ValueError(key)
                np.linalg.cholesky(mass)
                for a in ANCHORS:
                    t = a+W
                    h = history(data,t,tau,mass)[0]
                    np.testing.assert_allclose(h[-1,:6],data['state'][t,:6],atol=1e-6)
                    np.testing.assert_allclose(h[-2,12:18],tau[t-1])
                    np.testing.assert_allclose(h[-2,6:12],data['sent'][t-1,:6],atol=1e-6)
                    n += 1
        print(split,n,flush=True)
    if len(ids)!=1200 or len(files)!=1200:
        raise ValueError('Incomplete corpus')
    print('PASS',len(ids),flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
