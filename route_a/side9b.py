"""Alternate observations for insertion, with exactly the same physical trajectory."""
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from .build9b import ROOT, Contact, scenario, digest, write, ANCHORS
from .motion_data import visual_delta
from .tasks9 import WARM

_ENGINE = None


def pin_camera(m):
    c = m.cam("overview")
    c.pos[:] = [.285,-.45,.18]
    z = c.pos-[.285,0,.085]
    z /= np.linalg.norm(z)
    x = np.array([1.,0,0])
    mj.mju_mat2Quat(c.quat,np.stack([x,np.cross(z,x),z],1).flatten())


def replay(row):
    global _ENGINE
    if _ENGINE is None:
        env = Contact("insert")
        pin_camera(env.model)
        _ENGINE = env,mj.Renderer(env.model,240,320)
    env,r = _ENGINE
    spec = scenario("insert",row["group"],row["branch"])
    env.configure(spec)
    path = ROOT/(row["id"]+".npz")
    assert digest(path)==row["sha256"]
    with np.load(path,allow_pickle=False) as f:
        positions = f["qpos"]
    def frame(t):
        env.data.qpos[:] = positions[WARM+t]
        env.cues(t,spec["path"])
        mj.mj_forward(env.model,env.data)
        r.update_scene(env.data,camera="overview")
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        return r.render().copy()
    current = np.stack([frame(t) for t in ANCHORS])
    previous = np.stack([current[0]]+[frame(t-4) for t in ANCHORS[1:]])
    dst = ROOT/"side"/path.name
    with dst.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,overview=current,previous=previous)
    dst.with_suffix(".tmp").replace(dst)
    visible = int(sum(visual_delta(a,b,True)[3] for a,b in zip(previous[1:],current[1:])))
    return dict(id=row["id"],sha256=digest(dst),visible=visible)


if __name__=="__main__":
    assert mj.__version__=="2.3.7"
    path = ROOT/"manifest.json"
    rows = [row for row in json.loads(path.read_bytes())["episodes"] if row["task"]=="insert"]
    (ROOT/"side").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(replay,rows))
    write(ROOT/"side/index.json",dict(parent=digest(path),episodes=results))
    print(len(results),sum(r["visible"] for r in results))
