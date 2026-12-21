"""Run real Phase 9 batches through a tiny pi05 prefix and both losses on CPU."""
from dataclasses import replace

import jax
import numpy as np
from openpi.models import gemma

from .alicia_d import DEFAULT, episode, require, save, sha
from .model import config, RouteA
from .prefix import PrefixPolicy
from .train_prefix import datasets


def check():
    train, val = datasets(alicia_d=True)
    zero, _ = datasets(alicia_d=True,zero_edges=True)
    raw, masked = train.raw(0), zero.raw(0)
    require(raw[0][1].any() and not masked[0][1].any(),"geometry ablation")
    for i,(left,right) in enumerate(zip(jax.tree.leaves(raw),jax.tree.leaves(masked),strict=True)):
        if i!=1:
            np.testing.assert_array_equal(left,right)
    key = jax.random.key(9)
    cfg = replace(config(small=True),max_token_len=200)
    policy = PrefixPolicy(RouteA(cfg.create(key),cfg,"D",key),key,
                          gemma.get_config(cfg.paligemma_variant).width)
    result = dict(backend=jax.default_backend(),backbone=cfg.paligemma_variant,zero_edges_check=True,
                  manifest_sha256=sha(DEFAULT/"manifest.json"))
    for split, ds in [("train",train),("validation",val)]:
        indices = [0,len(ds)-1]
        batch = ds.batch(indices)
        obs, a, history, velocity, valid = batch
        require(a.shape==(2,20,32) and velocity.shape==(2,20,6),"targets")
        require(np.array_equal(valid.sum(axis=1),[20,1]),"mask")
        require(not np.asarray(obs.tokenized_prompt_mask)[:,-6:].any(),"reserved prefix")
        for k in ("base_0_rgb","left_wrist_0_rgb","right_wrist_0_rgb"):
            require(obs.images[k].shape==(2,224,224,3) and
                    np.all(np.asarray(obs.image_masks[k])==(k!="right_wrist_0_rgb")),k)
        for i,index in enumerate(indices):
            e, step = ds.locate(index)
            d = episode(ds.root,e["id"])
            t = ds.pre+step
            n = int(valid[i].sum())
            decoded = ds.adapter.decode(a[i],d["state"][t])
            np.testing.assert_allclose(decoded[:n],d["sent"][t:t+n],atol=1e-4,rtol=1e-6)
            np.testing.assert_allclose(decoded[n:],np.broadcast_to(decoded[n-1],decoded[n:].shape))
        tokens, mask = policy.tokens(history)
        require(tokens.shape[:2]==(2,6) and np.asarray(mask).all(),"prefix")
        loss, metrics = policy.loss(key,batch,"V4",False)
        scalars = {k:float(v) for k,v in dict(loss=loss,**metrics).items()}
        require(np.isfinite(list(scalars.values())).all(),"loss")
        result[split] = dict(windows=len(ds),valid=valid.sum(axis=1).tolist(),
                             prefix=list(tokens.shape),metrics=scalars)
        print(split,result[split],flush=True)
    save(DEFAULT/"smoke.json",result)


if __name__=="__main__":
    check()
