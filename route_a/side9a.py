"""Replay only push observations from a symmetric side view, retaining the same split and actions."""
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from .build9a import ANCHORS, ROOT, Table, WARM, scenario
from .motion_data import digest, visual_delta, write

_ENGINE = None


def side_camera(m):
    cam = m.cam("overview")
    cam.pos[:] = [.285, -.60, .36]
    z = cam.pos-[.285,0,.04]
    z /= np.linalg.norm(z)
    x = np.array([1.,0.,0.])
    mj.mju_mat2Quat(cam.quat,np.stack([x,np.cross(z,x),z],1).flatten())


def replay(row):
    global _ENGINE
    if _ENGINE is None:
        env = Table(render=False)
        env.model.vis.quality.offsamples = 1
        side_camera(env.model)
        _ENGINE = env, mj.Renderer(env.model,240,320)
    env, renderer = _ENGINE
    spec = scenario("push",row["group"],row["branch"])
    env.configure("push",spec)
    path = ROOT/(row["id"]+".npz")
    assert digest(path)==row["sha256"]
    with np.load(path,allow_pickle=False) as f:
        q = f["qpos"]
        np.testing.assert_allclose(f["reference"],spec["path"])
    def frame(i):
        env.data.qpos[:] = q[WARM+i]
        env.cues(i,spec["path"])
        mj.mj_forward(env.model,env.data)
        renderer.update_scene(env.data,camera="overview")
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render().copy()
    current = np.stack([frame(t) for t in ANCHORS])
    previous = np.stack([current[0]]+[frame(t-4) for t in ANCHORS[1:]])
    dst = ROOT/"side"/path.name
    with dst.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,overview=current,previous=previous)
    dst.with_suffix(".tmp").replace(dst)
    with np.load(dst,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["overview"],current)
        np.testing.assert_array_equal(f["previous"],previous)
    delta = np.array([visual_delta(a,b,True) for a,b in zip(previous,current)])
    return dict(id=row["id"],sign=spec["sign"],sha256=digest(dst),
                visible=int(delta[1:,3].sum()),correct=int((spec["sign"]*delta[3:6,0]>0).sum()))


if __name__=="__main__":
    assert mj.__version__=="2.3.7"
    manifest = ROOT/"manifest.json"
    rows = [r for r in json.loads(manifest.read_bytes())["episodes"] if r["task"]=="push"]
    (ROOT/"side").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(replay,rows))
    write(ROOT/"side"/"index.json",dict(parent=digest(manifest),episodes=results))
    for sign in (-1,1):
        group = [r for r in results if r["sign"]==sign]
        print(sign,len(group),sum(r["visible"] for r in group),sum(r["correct"] for r in group))
