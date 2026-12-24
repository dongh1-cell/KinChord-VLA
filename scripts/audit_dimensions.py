"""Offline audit of the three historical six-task runs. Run from the repository root."""
import collections
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path.cwd()), str(Path("vendor/openpi/src").resolve())]
from route_a.build9a import ANCHORS
from route_a.data import window
from route_a.inputs import Adapter, TOKEN_FILE, prompt_ids
from route_a.six9 import Six
from route_a.tasks9 import WARM


def inspect_graphs():
    """Trace production shapes only. Use the real dynamics graph instead of loading its weights."""
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from route_a.control90 import SevenControl
    from route_a.dynamics import Dynamics, prepare
    from route_a.joint89 import create_joint
    from route_a.pi05_baseline import Pi05Baseline

    def shape_params(path, small):
        x=prepare(jnp.zeros((1,54,92)),jnp.zeros((1,32,6),bool),jnp.ones(1,bool))
        p=Dynamics().init(jax.random.key(1),x)["params"]
        return {n:p[n] for n in ("encoder","decoder")}

    base, result = None, {}
    for build in (Pi05Baseline, SevenControl, lambda key:create_joint(key,"full",None,False,None)):
        with patch("route_a.joint89.physical_params", shape_params):
            net = nnx.eval_shape(build,jax.random.key(8801))
        spec,groups = {},collections.Counter()
        for path,x in jax.tree_util.tree_flatten_with_path(nnx.state(net,nnx.Param))[0]:
            keys=tuple(getattr(k,"key",None) for k in path)
            if keys[:2]==("expert","base"):
                spec[keys]=(x.shape,str(x.dtype))
                is_vlm=keys[2]=="PaliGemma" and not any(str(k).endswith("_1") for k in keys)
                role="vision_language" if is_vlm else "expert"
            else:
                role="physics" if keys[0]=="physics" else "new"
            groups[role]+=x.size
        if base is None:
            base=spec
        require(base==spec and len(spec)>0,"shared parameter mismatch")
        result[type(net).__name__]=dict(groups=groups,shared_arrays=len(spec),
            projections={k[2]:v for k,v in spec.items() if k[2] in ("action_in_proj","action_out_proj")
                         and k[3]=="kernel"})
    return result


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def receipt_audit():
    out = Path("outputs")
    runs = [out/"pi05base01", out/"overnight90/control7/full", out/"joint02"]
    records = [json.loads((run/"config.json").read_bytes()) for run in runs]
    shared = {}
    for k in ("scope","seed","steps","every","eval_batches","batch","lr","tiny","overfit",
              "direct_only","dataset","devices","base"):
        require(len({c[k] for c in records}) == 1, k)
        shared[k] = records[0][k]
    hashes = [{p:h for p,h in c["inputs"].items() if p.startswith("datasets/")} for c in records]
    require(hashes[0] == hashes[1] == hashes[2] and len(hashes[0]) == 7, "dataset index")
    for p,h in hashes[0].items():
        require(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h, p)
    for k in ("pi0.py","kinchord.py"):
        require(len({c["source"][k] for c in records}) == 1, k)
    details = {}
    for run,c in zip(runs,records):
        log = run/"full.log" if run != runs[1] else run.parents[1]/"control7.log"
        lines = [json.loads(x) for x in log.read_text().splitlines() if x.startswith("{")]
        require(lines[-1]["stage"]=="DONE" and lines[-1]["step"]==shared["steps"],run)
        val = [x for x in lines if x["stage"]=="sample_val"]
        require(all(x["windows"]==120 for x in val),run)
        best = min(val,key=lambda x:x["normalized_joint_mae"])
        require(best["step"]==json.loads((run/"best.json").read_bytes())["step"],run)
        norms = np.array([x["norm"] for x in lines if x["stage"]=="training"])
        details[str(run)] = dict(params=next(x["trainable"] for x in lines if x["stage"]=="ready"),
            best=best["step"], validations=len(val), log_samples=len(norms),
            norms_over_one=int((norms>1).sum()), norm_median=float(np.median(norms)))
    return dict(shared=shared, runs=details)


def inspect_windows(split):
    ds = Six(split)
    require(TOKEN_FILE.exists(), "Local tokenizer required")
    adapter = Adapter(ds.air.bounds)
    states,actions,lengths,valid,by_task = [],[],[],[],{}
    for key,r in ds.rows.items():
        if r["split"] != split:
            continue
        root = (ds.air if key in ds.air.rows else ds.contact).root
        with np.load(root/(key+".npz"),allow_pickle=False) as z:
            data = {k:z[k] for k in ("sent","state","time","edges","qvel","frames")}
        require(list(data["frames"])==list(ANCHORS), key)
        for frame in ANCHORS:
            t = WARM+frame
            _,a,_,mask = window(data,t)
            v = adapter.normalize(a[mask],"actions")
            s = adapter.normalize(data["state"][t],"state")
            _,text = prompt_ids(adapter.processor,s,r["prompt"])
            lengths.append(int(text.sum()))
            require(not text[-8:].any(),key)
            states.append(s)
            actions.append(v)
            valid.append(int(mask.sum()))
            by_task.setdefault(r["task"],[]).append(s)
    st = np.stack(states)
    act = np.concatenate(actions)
    bins = np.digitize(st,np.linspace(-1,1,257)[:-1])-1
    coverage = dict(windows=len(st),valid_steps=len(act),valid=dict(collections.Counter(valid)),
        token_range=[min(lengths),max(lengths)],state_bins=[len(np.unique(z)) for z in bins.T],
        below_zero_bin=(bins<0).sum(0).tolist(),state_above_one=(st>1).sum(0).tolist(),
        action_outside=(abs(act)>1).sum(0).tolist(),action_std=act.std(0).round(5).tolist(),
        state_outside_by_task={k:(abs(np.stack(x))>1).sum(0).tolist() for k,x in by_task.items()})
    if split=="val":
        sample = ds.epoch(998)[:120]
        coverage["selected"] = dict(tasks=dict(collections.Counter(ds.rows[k]["task"] for k,_ in sample)),
            unique_trajectories=len({k for k,_ in sample}),anchors=dict(collections.Counter(t for _,t in sample)),
            actions_per_batch=dict(collections.Counter(sum(min(20,80-t) for _,t in sample[i:i+4])
                                                        for i in range(0,120,4))))
    return coverage


if __name__=="__main__":
    audit=receipt_audit()
    audit["graphs"]=inspect_graphs()
    for partition in ("train","val","test"):
        audit[partition]=inspect_windows(partition)
    print(json.dumps(audit,indent=2))
