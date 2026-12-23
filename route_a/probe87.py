"""CPU probe of the actual M1 joint and motion projections, without the backbone."""
import argparse
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from .dataset9a import Pilot9
from .fusion87 import M1, extra
from .model import JointFeatures
from .motion85 import init_projection, prefix
from .motion_data import digest, write
from .pilot import load
from .prefix import PrefixPolicy
from .tasks9 import TASKS


class Stub(nnx.Module):
    def __init__(self):
        self.physics = JointFeatures(nnx.Rngs(0))


def probe(seed, path, six=False):
    if digest(path)!=M1[seed]:
        raise ValueError("Unexpected weights")
    model = PrefixPolicy(Stub(),jax.random.key(6042),2048)
    from .prefix import prefix_params
    joint = nnx.state(model,nnx.All(nnx.Param,prefix_params))
    # Six attention leaves precede the joint and visual subtrees in Phase 8.6.
    with np.load(path,allow_pickle=False) as f:
        att = tuple(jax.ShapeDtypeStruct(f[f"arr_{i}"].shape,np.float32) for i in range(6))
    step,p = load(path,dict(att=att,joint=joint,motion=init_projection(seed,2048)))
    assert step==600
    nnx.update(model,p["joint"])
    if six:
        from .six9 import Six, TASKS as tasks
        ds = Six("val")
    else:
        tasks = TASKS
        ds = Pilot9("val",side_push=True)
    stats = []
    for task in tasks:
        for b in range(4):
            for t in (0,36,72):
                _,_,h,_,_,x = ds.example(f"{task}_40_{b}",t)
                original,valid,_ = prefix(p["motion"],x)
                for method in ("mean","attention"):
                    def project(g):
                        return extra(model,dict(p,gate=g),h,x,method)[0]
                    gate = jnp.zeros(2048)
                    got,mask,_ = extra(model,dict(p,gate=gate),h,x,method)
                    np.testing.assert_array_equal(got,original)
                    np.testing.assert_array_equal(mask,valid)
                    grad = jax.grad(lambda g:project(g).sum())(gate)
                    effect = float(jnp.max(jnp.abs(project(gate+.1)-original)))
                    norm = float(jnp.linalg.norm(grad))
                    assert np.isfinite(norm) and (norm>0)==(t>0) and (effect>0)==(t>0)
                    stats.append(dict(task=task,branch=b,t=t,method=method,gradient=norm,effect=effect))
    out = Path("outputs/probe87")
    out.mkdir(parents=True,exist_ok=True)
    write(out/("six.json" if six else "prefix.json"),dict(seed=seed,checks=len(stats),max_initial_error=0,records=stats))
    print(len(stats),"prefix checks passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=8501)
    parser.add_argument("--six",action="store_true")
    parser.add_argument("--root",type=Path,default=Path("weights/m1_probe"))
    args = parser.parse_args()
    probe(args.seed,args.root/f"M1_{args.seed}/weights.npz",args.six)
