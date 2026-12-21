"""Offline forward prediction with ridge regression. All inputs stop at the predicted interval."""
from pathlib import Path
import json
import numpy as np
import mujoco

from .environment import AliciaMPickPlaceEnv
from .data import record

ALPHAS = (0.01, 1., 100.)
HORIZONS = (1, 4, 12, 20)


def features(d, h):
    n = len(d["sent"]) - h + 1
    t = np.arange(n)
    q = d["state"][:n,:6]
    # Only the command sequence through the interval being predicted is provided.
    u = d["sent"][t[:,None]+np.arange(h)]
    delta = u[:,:,:6] - q[:,None,:]
    past = t[:,None]+np.arange(-7,1)
    valid = past >= 0
    i = np.maximum(0,past)
    rate = d["qvel"][i]
    err = d["sent"][np.maximum(i-1,0),:6] - d["state"][i,:6]
    err[i == 0] = 0
    nodes = np.concatenate([q[:,None,:], rate*valid[...,None],
                            err*valid[...,None],delta],axis=1)
    grip = np.c_[d["state"][:n,6],u[:,:,6]]/1000
    plain = np.c_[nodes.reshape(n,-1),grip]
    edges = d["edges"][:n].reshape(n,-1)
    y = np.diff(d["state"][:,:6], axis=0)[h-1:]/.05
    return dict(axis=nodes, full=plain, geometry=np.c_[plain,edges],
                grip=grip, target=y, hold=d["qvel"][:n])


def fit(x, y, test):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-7] = 1
    x, test = (x-mean)/scale, (test-mean)/scale
    mu = y.mean(0)
    cov, rhs = x.T@x, x.T@(y-mu)
    return np.stack([test @ np.linalg.solve(cov+a*np.eye(cov.shape[0]),rhs)+mu for a in ALPHAS])


def evaluate(episodes, h):
    fs = [features(d,h) for d in episodes]
    z = {k:np.concatenate([x[k] for x in fs]) for k in fs[0]}
    n = len(fs[0]["target"])
    split, nv = n*32, n*8
    # Same expert phase, different scene, shuffled independently in each split.
    z["other_scene"] = z["geometry"].copy()
    for start, end in ((0,split),(split,split+nv),(split+nv,len(z["full"]))):
        block = z["other_scene"][start:end,z["full"].shape[1]:]
        block[:] = np.roll(block,n,axis=0)
    y = z["target"]
    def regress(x, y):
        return fit(x[:split],y[:split],x[split:])
    pred = {k:regress(z[k],y) for k in ("full","geometry","other_scene")}
    pred["axis"] = np.stack([regress(np.c_[z["axis"][:,:,j], z["grip"]], y[:,j])
                              for j in range(6)],axis=-1)
    pred["hold"] = z["hold"][None,split:]
    result = {}
    for name, p in pred.items():
        errors = abs(p-y[None,split:])
        choice = errors[:,:nv].mean((1,2)).argmin()
        by_scene = errors[choice,nv:].reshape(-1,n,6).mean((1,2))
        result[name] = dict(mae=float(by_scene.mean()), scene_mae=by_scene.tolist(),
                            alpha=None if name=="hold" else ALPHAS[choice])
    return result


if __name__ == "__main__":
    env = AliciaMPickPlaceEnv(render=False)
    try:
        episodes = [record(env, seed) for seed in range(61000,61056)]
        perturbed = [record(env, seed, perturb_rad=.003) for seed in range(61000,61056)]
    finally:
        env.close()
    result = {"mujoco":mujoco.__version__, "expert_success":int(sum(d["success"] for d in episodes)),
              "perturb_rad":.003, "perturbed_success":int(sum(d["success"] for d in perturbed)),
              "split":[32,8,16], "seeds":[61000,61055]}
    for name, group in [("expert", episodes), ("shift", episodes[:40]+perturbed[40:]),
                        ("retrained", perturbed)]:
        result[name] = {}
        for h in HORIZONS:
            metrics = evaluate(group,h)
            result[name][h] = metrics
            print(name,h, {k:round(v["mae"],6) for k,v in metrics.items()})
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/baseline.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
