"""Frozen validation and leakage tests before any optimization."""
from pathlib import Path
import guard97
guard97.acquire()
import time,json,numpy as np
from retaincore97 import dataset,evaluate,predict,features,BATCH,check,digest,jax
from pack97 import save
from route_a.dyn_eval import restore
from route_a.joint89 import physical_params
path=Path('pretrained/physics01/best.msgpack')
check(digest(path)=='a9e4f13d3d1ee7b4be8089254d55c4085829a90d45abc290aa7e11e234683883','source hash')
check(len(jax.local_devices())==1 and jax.default_backend()=='gpu','expected GPU')
print(jax.devices(),flush=True)
physical_params(path,False)
p=restore(path)
params={k:sum(v.size for v in jax.tree.leaves(tree)) for k,tree in p.items()}
valid=dataset('val')
h,y=valid[0][:BATCH],valid[1][:BATCH]
u=y[:,:,:6].copy()
alt=u.copy()
alt[:,10:]+=0.025
one,z=predict(p,h,u)
other,w=predict(p,h,alt)
np.testing.assert_array_equal(z,w)
for k in one:
    np.testing.assert_allclose(one[k][:,:10],other[k][:,:10],rtol=0.,atol=1e-6)
check(float(np.abs(np.array(one['velocity'][:,10:])-np.array(other['velocity'][:,10:])).max())>1.e-5,'decoder response')
t=time.monotonic()
scores=evaluate(p,valid)
stats=jax.devices()[0].memory_stats()
m=dict(device=jax.devices()[0].device_kind,weights=digest(path),params=params,validation=valid[-1],
       memory_peak=stats.get('peak_bytes_in_use'),seconds=time.monotonic()-t,tokens=list(z.shape),
       causal=True,scores=scores)
save(Path('reports/frozen.json'),m)
print(json.dumps({k:v for k,v in m.items() if k not in ('scores','validation')}))
for k in ('tasks','natural','replay','paired'):print(k,scores[k])
