"""Phase 9: offline transfer windows for the pinned Alicia-D LeRobot dataset."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from .alicia_video import ROOT, RAW, CACHE, VIEWS, grid, sha
from .build_dataset import stats, require, save
from .data import feedback_features, window
from .dataset import Dataset
from .fetch_alicia_d import REV

XML = Path(".cache/synria/synriard/mjcf/Alicia_D_v5_6/Alicia_D_v5_6_gripper_100mm.xml")
XML_HASH = "81deb0a6faef38abe50c6dbd1fdaefe6242e49d80b758fb469fec60765b7bbd1"
DEFAULT = ROOT/"transfer_v1"
PROMPT = "Follow the demonstrated arm and gripper motion."
NAMES = [f"joint{i}.pos" for i in range(1,7)] + ["gripper.pos"]
PRE = 9


def rig():
    require(sha(XML)==XML_HASH,"Expected pinned Alicia-D v5.6 kinematics")
    model = mujoco.MjModel.from_xml_path(str(XML))
    require([model.joint(i).name for i in range(6)]==[f"Joint{i}" for i in range(1,7)],"joint order")
    return SimpleNamespace(model=model,site_id=model.site("tool0_site").id)


def read_source(i):
    import pyarrow.parquet as pq
    name = f"chunk-000/file-{i:03d}.parquet"
    meta, = pq.read_table(RAW/"meta/episodes"/name).to_pylist()
    data = pq.read_table(RAW/"data"/name)
    n = len(data)
    require(meta["length"]==n and meta["episode_index"]==i and meta["data/file_index"]==i,
            f"episode {i}")
    require(meta["data/chunk_index"]==0 and meta["dataset_to_index"]==meta["dataset_from_index"]+n,
            f"episode offsets {i}")
    for key, value in (("task_index",0),("episode_index",i),("frame_index",np.arange(n)),
                       ("index",meta["dataset_from_index"]+np.arange(n))):
        require(np.all(data[key].to_numpy()==value), f"{key} {i}")
    require(np.max(abs(data["timestamp"].to_numpy()-np.arange(n)/30))<1e-5,f"clock {i}")
    for view in VIEWS:
        k = f"videos/observation.images.{view}/"
        require(meta[k+"chunk_index"]==0 and meta[k+"file_index"]==i and
                meta[k+"from_timestamp"]==0 and abs(meta[k+"to_timestamp"]-n/30)<1e-5,f"video {i}")
    state, action = [np.asarray(data[k].to_pylist(),dtype=np.float64) for k in ("observation.state","action")]
    for x in (state,action):
        require(x.shape==(n,7) and np.isfinite(x).all() and np.all((x[:,6]>=0)&(x[:,6]<=1000)),
                f"channels {i}")
        x[:,:6] = np.deg2rad(x[:,:6])
    return meta,state,action


def targets(d, start):
    n = len(d["sent"])
    anchor,offset = np.nonzero(np.arange(start,n)[:,None]+np.arange(20)<n)
    anchor += start
    actions = d["sent"][anchor+offset].astype("f")
    actions[:,:6] -= d["state"][anchor,:6]
    return actions


def build(out):
    import pyarrow.parquet as pq
    snapshot = json.loads((ROOT/"verified.json").read_text())
    require(snapshot["revision"]==REV and snapshot["files"]==2008,"snapshot")
    info = json.loads((RAW/"meta/info.json").read_text())
    require(info["robot_type"]=="alicia_d_follower" and info["fps"]==30 and
            info["total_episodes"]==501 and info["total_tasks"]==1,"schema")
    for k in ("observation.state","action"):
        require(info["features"][k]["names"]==NAMES,"channels")
    env = rig()
    out.mkdir(exist_ok=True,parents=True)
    if (out/"manifest.json").exists():
        raise FileExistsError("Use a fresh folder to rebuild a completed export")
    records,states,actions = [],[],[]
    seen = set()
    native = 0
    task = pq.read_table(RAW/"meta/tasks.parquet").to_pylist()[0]["__index_level_0__"]
    for i in range(501):
        meta,q,u = read_source(i)
        require(meta["tasks"]==[task] and meta["dataset_from_index"]==native,f"sequence {i}")
        native += len(q)
        signature = hashlib.sha256(q.tobytes()+u.tobytes()).hexdigest()
        require(signature not in seen, f"duplicate source {i}")
        seen.add(signature)
        ids = grid(len(q))
        observed = ids/30.
        age = np.maximum(np.arange(len(ids))*.05-observed,0.)
        state = q[ids]
        speed,edges = feedback_features(env,state,timestamps=observed)
        d = dict(state=state, sent=u[ids[:-1]], time=observed, source_frame=ids,
                 age=age, qvel=speed, edges=edges.astype("f"))
        split = "train" if i<450 else "validation"
        if split=="train":
            states.append(state[PRE:-1])
            actions.append(targets(d,PRE))
        folder = f"{i:03d}"
        dest = out/(folder+".npz")
        np.savez(dest,**d)
        videos = {}
        for view in VIEWS:
            receipt = json.loads((CACHE/folder/(view+".json")).read_text())
            require(receipt["frames"]==len(q) and receipt["samples"]==len(ids), f"camera {i} {view}")
            videos[view] = receipt
        records.append(dict(id=folder,split=split,frames=len(q),anchors=len(ids)-PRE-1,
                            sha256=sha(dest),videos=videos,source_sha256=signature))
        if i%50==0:
            print(i,native,flush=True)
    require(native==info["total_frames"]==185137,"total")
    save(out/"norm_stats.json",stats(states,actions))
    save(out/"manifest.json",dict(dataset="alicia_d_v1",source=snapshot,source_task=task,
                                  prompt=PROMPT,geometry=XML.name,geometry_sha256=XML_HASH,
                                  pre=PRE,history=8,horizon=20,episodes=records,
                                  norm_sha256=sha(out/"norm_stats.json")))
    print("exported",out,native,flush=True)


@lru_cache(maxsize=12)
def episode(root, eid):
    with np.load(root/(eid+".npz"),allow_pickle=False) as f:
        d = dict(f)
    for key,view in (("overview","front_camera"),("wrist_d405","wrist_camera")):
        d[key] = np.load(root.parent/"rgb20"/eid/(view+".npy"),mmap_mode="r",allow_pickle=False)
    return d


class AliciaD(Dataset):
    """Matches Dataset.batch, Dataset.batches and the Route A loss signature."""
    def __init__(self,split,root=DEFAULT,*,zero_edges=False):
        self.root = Path(root).resolve()
        self.zero_edges = zero_edges
        m = json.loads((self.root/"manifest.json").read_text())
        require(m["dataset"]=="alicia_d_v1" and m["source"]["revision"]==REV,"dataset")
        require((m["history"],m["pre"],m["horizon"])==(8,PRE,20) and
                m["geometry_sha256"]==XML_HASH and m["prompt"]==PROMPT,"schema")
        self.episodes = [e for e in m["episodes"] if e["split"]==split]
        require(bool(self.episodes),"empty split")
        self.ends = np.cumsum([e["anchors"] for e in self.episodes])
        self.pre = m["pre"]
        self.prompt = m["prompt"]
        require(sha(self.root/"norm_stats.json")==m["norm_sha256"],"normalization digest")
        self.stats = json.loads((self.root/"norm_stats.json").read_text())
        self.adapter = None

    def __len__(self):
        return int(self.ends[-1])

    def locate(self,index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends,index)
        start = int(self.ends[i-1]) if i else 0
        return self.episodes[i], int(index)-start

    def _window_source(self,index):
        record,step = self.locate(index)
        d = episode(self.root,record["id"])
        if self.zero_edges:
            d = dict(d,edges=np.broadcast_to(np.float32(0),d["edges"].shape))
        return d,self.pre+step

    def raw(self,index):
        return window(*self._window_source(index))

    def __getitem__(self,index):
        from .inputs import Adapter
        if self.adapter is None:
            self.adapter = Adapter(self.stats,task=self.prompt)
        return self.adapter.example(*self._window_source(index))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=DEFAULT)
    build(parser.parse_args().out)
