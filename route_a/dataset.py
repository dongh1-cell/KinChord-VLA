"""Read-only Route A training windows. No thesis imports or simulation during iteration."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import window


@lru_cache(maxsize=12)
def load_episode(folder):
    # Never expose privileged outcome, tray speed, future positions or replay signals to the network.
    return {key:np.load(folder/(key+".npy"), mmap_mode="r", allow_pickle=False)
            for key in ("time","state","sent","qvel","edges","overview","wrist_d405")}


class Dataset:
    def __init__(self, root, split, task=None):
        self.root = Path(root).resolve()
        manifest = json.loads((self.root/"manifest.json").read_text(encoding="utf8"))
        if manifest["preview"] or manifest["version"] != 1 or (manifest["history"],manifest["horizon"]) != (8,20):
            raise ValueError("Expected a complete Phase 3 v1 manifest")
        self.episodes = [e for e in manifest["episodes"] if e["split"]==split and
                         (task is None or task == e["task"])]
        if not self.episodes:
            raise ValueError(f"Empty split or task: {split}, {task}")
        self.pre = manifest["pre"]
        self.length = manifest["steps"]
        stats = (self.root/"norm_stats.json").read_bytes()
        if hashlib.sha256(stats).hexdigest()!=manifest["norm_sha256"]:
            raise ValueError("Training statistics digest mismatch")
        self.stats = json.loads(stats)
        self.adapter = None

    def __len__(self):
        return len(self.episodes)*self.length

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i, step = divmod(int(index),self.length)
        return self.episodes[i],step

    def raw(self,index):
        e,t = self.locate(index)
        return window(load_episode(self.root/e["id"]),t+self.pre)

    def __getitem__(self,index):
        from .inputs import Adapter
        if self.adapter is None:
            self.adapter = Adapter(self.stats)
        e,t = self.locate(index)
        return self.adapter.example(load_episode(self.root/e["id"]),self.pre+t,image_t=t)

    def batch(self,indices):
        import jax
        import jax.numpy as jnp
        return jax.tree.map(lambda *xs:jnp.concatenate(xs,axis=0),*(self[i] for i in indices))

    def batches(self,batch_size,seed=None,drop_last=False):
        if batch_size <= 0:
            raise ValueError("Expected positive batch size")
        order = np.arange(len(self))
        if seed is not None:
            np.random.default_rng(seed).shuffle(order)
        for i in range(0,len(self),batch_size):
            ids = order[i:i+batch_size]
            if len(ids)==batch_size or not drop_last:
                yield self.batch(ids)
