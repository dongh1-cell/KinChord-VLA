"""Compare token placements and check masked equivalence with the loaded D checkpoint."""
import argparse
from pathlib import Path

import flax.nnx as nnx
import jax
import numpy as np
from .prefix import setup
from .pilot import DATA, write_json
from .dataset import Dataset


def check(run):
    graph, initial, fixed = setup(run,"V4")
    val = Dataset(DATA,"validation")
    indices = np.random.default_rng(2026).permutation(len(val))[:32]
    scores = {}
    for mode in ("baseline","masked","before","after","reserved","scaled"):
        @jax.jit
        def forward(p,f,key,batch):
            m = nnx.merge(graph,p,f)
            obs,act,h,y,mask = batch
            extra = None
            if mode != "baseline":
                placement = mode if mode in ("before","after") else "reserved"
                tokens, valid = m.tokens(h,masked=mode=="masked")
                extra = (tokens * (0.05 if mode=="scaled" else 1.), valid, placement)
            _,stats = m.expert.loss(key,obs,act,h,y,mask,train=False,metrics=True,extra_prefix=extra)
            return stats["flow"]
        values = []
        for i in range(0,len(indices),4):
            batch = val.batch(indices[i:i+4])
            values.append((float(forward(initial,fixed,jax.random.key(i),batch)), int(batch[-1].sum())))
        scores[mode] = sum(v*n for v,n in values)/sum(n for _,n in values)
        print(mode, scores[mode],flush=True)
    obs,_,hist,_,_ = val[32]
    results = {}
    for mode in ("V0","masked","V4"):
        @jax.jit
        def sample(p,f,obs,hist):
            return nnx.merge(graph,p,f).sample(jax.random.key(42),obs,hist,mode)
        results[mode] = np.asarray(sample(initial,fixed,obs,hist))
    scores["masked_action_max"] = float(abs(results["masked"]-results["V0"]).max())
    scores["enabled_action_max"] = float(abs(results["V4"]-results["V0"]).max())
    print(scores,flush=True)
    write_json(run/"placement.json",scores)
    if (abs(scores["masked"]-scores["baseline"]) > 1e-5 or
            scores["masked_action_max"] > 1e-5 or scores["enabled_action_max"] < 1e-5):
        raise ValueError("Prefix control failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    check(parser.parse_args().run)
