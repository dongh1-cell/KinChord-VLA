"""M1 batches for the grouped pilot. Simulation labels never enter policy inputs."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from .build9a import ANCHORS, NORM, REFERENCE, ROOT, split
from .inputs import Adapter
from .motion_data import digest, visual_delta
from .tasks9 import TASKS, WARM


def catalog(root=ROOT, tasks=TASKS):
    m = json.loads((root/"manifest.json").read_bytes())
    if digest(root/"protocol.json") != m["protocol"]:
        raise ValueError("Manifest protocol mismatch")
    rows = {}
    for row in m["episodes"]:
        task, g, b = row["task"], row["group"], row["branch"]
        key = f"{task}_{g:02}_{b}"
        if key != row["id"] or key in rows or split(g) != row["split"]:
            raise ValueError(key)
        rows[key] = row
    expected = {f"{t}_{g:02}_{b}" for t in tasks for g in range(50) for b in range(4)}
    if set(rows) != expected:
        raise ValueError("Incomplete pilot")
    return rows


def schedule(rows, partition, seed, tasks=TASKS):
    """One shuffled epoch. Each consecutive group balances tasks."""
    if partition not in ("train", "val", "test"):
        raise ValueError(partition)
    rng = np.random.default_rng(seed)
    pools = []
    for task in tasks:
        pool = [(k, t) for k, row in rows.items() if row["task"] == task
                and row["accepted"] and row["split"] == partition for t in ANCHORS]
        rng.shuffle(pool)
        pools.append(pool)
    if not pools[0] or len(set(map(len, pools))) != 1:
        raise ValueError("Incomplete balanced partition")
    result = []
    for triple in zip(*pools, strict=True):
        result.extend(triple[i] for i in rng.permutation(len(tasks)))
    return result


def read_arrays(path, expected, fields):
    # Hash and decode the same snapshot. Side cameras replace two large arrays.
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Trajectory checksum mismatch: {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        return {k:archive[k] for k in fields}


class Pilot9:
    visual_motion = True  # Default also applies to previously constructed snapshots.

    def __init__(self, partition="train", root=ROOT, norm=REFERENCE, *, side_push=False, tasks=TASKS, side_task=None,
                 visual_motion=True):
        self.visual_motion = visual_motion
        if digest(norm) != NORM:
            raise ValueError("Wrong M1 bounds")
        self.root = root
        self.bounds = json.loads(norm.read_bytes())
        self.tasks = tasks
        self.rows = catalog(root,tasks)
        self.partition = partition
        self.side = {}
        if side_push:
            side_task = "push"
        if side_task:
            if side_task not in tasks:
                raise ValueError(side_task)
            index = json.loads((root/"side"/"index.json").read_bytes())
            if index["parent"] != digest(root/"manifest.json"):
                raise ValueError("Different parent trajectories")
            self.side = {r["id"]:r["sha256"] for r in index["episodes"]}
            if set(self.side) != {k for k,r in self.rows.items() if r["task"]==side_task}:
                raise ValueError("Incomplete side views")

    def epoch(self, seed):
        return schedule(self.rows, self.partition, seed,self.tasks)

    @lru_cache(maxsize=12)
    def adapter(self, prompt):
        from copy import copy
        if not hasattr(self, "_shared"):
            self._shared = Adapter(self.bounds)
        adapter = copy(self._shared)
        adapter.task = prompt
        return adapter

    @lru_cache(maxsize=8)
    def episode(self, key):
        row = self.rows[key]
        if self.partition != row["split"] or not row["accepted"]:
            raise ValueError(key)
        path = self.root/(key+".npz")
        fields = ("frames","state","sent","qvel","edges","time","wrist_d405")
        views = ("overview","previous") if self.visual_motion else ("overview",)
        data = read_arrays(path,row["sha256"],fields if key in self.side else fields+views)
        if key in self.side:
            side = self.root/"side"/path.name
            data.update(read_arrays(side,self.side[key],views))
        return data

    def example(self, key, t, mode="real"):
        data = self.episode(key)
        i = ANCHORS.index(t)
        if data["frames"][i] != t:
            raise ValueError("Image alignment")
        adapter = self.adapter(self.rows[key]["prompt"])
        batch = adapter.example(data, t+WARM, image_t=i)
        if np.asarray(batch[0].tokenized_prompt_mask)[0,-7:].any():
            raise ValueError("Prefix overlaps task text")
        if not self.visual_motion:
            return batch
        motion = visual_delta(data["previous"][i], data["overview"][i], t>=4, mode)
        return (*batch, motion[None])
