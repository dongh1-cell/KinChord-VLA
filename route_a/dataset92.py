"""Opt-in training and deployment adapter for feedback92 (32-D native pi05)."""
import json
from pathlib import Path

import numpy as np

from .build9a import ANCHORS, NORM, REFERENCE, split
from .build92 import ROOT
from .dataset9a import Pilot9, schedule
from .build_drag92 import ROOT as DRAG_ROOT
from .drag92 import DragSimulator, PRE, TASKS as DRAG_TASKS
from .tasks9 import WARM
from .eval9 import TASKS, stability
from .feedback92 import Simulator
from .motion_data import digest
from .six9 import Six


def inputs92(root,drag=False):
    extra = ["drag92","build_drag92"] if drag else []
    return [REFERENCE, root/"protocol.json", root/"manifest.json",root/"loads"/"index.json",
            *(Path("route_a")/(key+".py") for key in
              ("dataset92","feedback92","build92","eval9","score9","data","inputs",
               "tasks9","contact9","dataset9a","six9","environment",*extra))]


def catalog92(root,drag=False):
    name92 = "drag92" if drag else "feedback92"
    tasks,branches = (DRAG_TASKS,12) if drag else (TASKS,8)
    total = 50*len(tasks)*branches
    meta = json.loads((root/"manifest.json").read_bytes())
    cfg = json.loads((root/"protocol.json").read_bytes())
    index = root/"loads"/"index.json"
    if (cfg["version"]!=name92+"-v1" or cfg["anchors"]!=list(ANCHORS)
            or cfg["warmup"]!=(PRE if drag else WARM) or cfg["branches"]!=branches
            or digest(root/"protocol.json")!=meta["protocol"] or digest(index)!=meta["load_index"]
            or cfg["norm"]!=NORM or digest(REFERENCE)!=NORM):
        raise ValueError("Invalid feedback92 protocol")
    files = json.loads(index.read_bytes())["files"]
    rows = {r["id"]:r for r in meta["episodes"]}
    if len(rows)!=total or len(meta["episodes"])!=total or len(files)!=total:
        raise ValueError("Incomplete feedback92 dataset")
    for task in tasks:
        for g in range(50):
            for b in range(branches):
                name = f"{task}_{g:02}_{b}"
                pair = f"{task}_{g:02}_{b%4}"
                r = rows[name]
                if ((r["task"],r["group"],r["branch"],r["split"],r["pair"])!=(task,g,b,split(g),pair)
                        or not r["accepted"] or r["prompt"]!=rows[pair]["prompt"]
                        or r["load_sha256"]!=files[name+".npz"]):
                    raise ValueError("Invalid pair: "+name)
    return rows


class _Branch(Pilot9):
    """Use Pilot9's observation whitelist. No raw material, load, goal or clock."""
    def __init__(self,root,rows,partition,tasks):
        self.partition = partition
        self.root = root/"episodes"
        self.rows = {k:v for k,v in rows.items() if v["task"] in tasks}
        self.tasks = tasks
        self.side = {}
        self.bounds = json.loads(REFERENCE.read_bytes())
        self.visual_motion = False


class Feedback92(Six):
    def __init__(self,partition,root=None,drag=False):
        if root is None:
            root = DRAG_ROOT if drag else ROOT
        self.partition = partition
        self.rows = catalog92(root,drag)
        self.warmup = PRE if drag else WARM
        self.tasks = DRAG_TASKS if drag else TASKS
        self.air = _Branch(root,self.rows,partition,self.tasks[:3])
        self.contact = _Branch(root,self.rows,partition,self.tasks[3:])

    def epoch(self,seed):
        return schedule(self.rows,self.partition,seed,self.tasks)

    def example(self,key,t):
        branch = self.air if key in self.air.rows else self.contact
        d = branch.episode(key)
        i = ANCHORS.index(t)
        if d["frames"][i]!=t:
            raise ValueError("Image alignment")
        return branch.adapter(self.rows[key]["prompt"]).example(d,t+self.warmup,image_t=i)


def scenes92(partition,drag=False):
    # Adjacent trials use the same visual input at t=0 and share a sampling seed.
    groups = {"test":range(45,50),"val":range(40,45)}[partition]
    tasks,deltas = (DRAG_TASKS,(0,4,8)) if drag else (TASKS,(0,4))
    return [(task,g,b+delta) for task in tasks for g in groups for b in range(4) for delta in deltas]


class Deployment92:
    def __init__(self,task,drag=False):
        self.task = task
        self.drag = drag
        self.sim = (DragSimulator if drag else Simulator)(task,render=True)

    def close(self):
        self.sim.close()

    def run(self,g,branch,policy,*,physical,visual_motion=False):
        if visual_motion:
            raise ValueError("feedback92 only supports current RGB")
        clipped = 0
        bounds = np.vstack([self.sim.m.actuator_ctrlrange[:6], [0.,1000.]])
        def control(t,prompt,image,wrist,states,sent,edges,torques,masses):
            nonlocal clipped
            if physical:
                from .joint89 import history
                h = history(dict(state=states,sent=sent,edges=edges),len(sent),torques,masses)
            else:
                h = ()
            raw = np.asarray(policy(t,states[-1].copy(),image,wrist,h,np.zeros(4,np.float32),prompt))
            if raw.shape!=(20,7) or not np.isfinite(raw).all():
                raise ValueError("Invalid decoded policy output")
            u = np.clip(raw,bounds[:,0],bounds[:,1])
            clipped += int(np.any((u!=raw)[:min(12,80-t)],axis=-1).sum())
            return u
        data,scores = self.sim.run(g,branch,mode="policy",policy=control,details=False)
        if physical:
            data["actuator_nm"] = data.pop("interval_nm")
        # stability() expects ten warmup steps. Keep the full history in the archive.
        delta = PRE-WARM if self.drag else 0
        metrics = stability({k:data[k][delta*(25 if k=="velocity500" else 1):]
                             for k in ("sent","state","velocity500")})
        scores.update(task=self.task,group=g,branch=branch,id=f"{self.task}_{g:02}_{branch}",
                      clipped=clipped,**metrics)
        return scores,data
