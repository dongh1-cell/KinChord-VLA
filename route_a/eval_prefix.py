"""VLM interventions. All arms share the original D weights and fresh evaluation seeds."""
import argparse
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from .closed_loop import BLOCK, SCENES, rollout
from .data import feedback_history
from .inputs import Adapter
from .pilot import DATA, write_json, digest
from .prefix import SOURCE, setup, restore

ARMS = ("V0","V4","V1","V3","V2","V3-off","V3-swap")


def evaluate(run, arm, scenes):
    variant = arm.split("-")[0]
    graph, params, fixed = setup(run,variant)
    checkpoint = SOURCE if variant=="V0" else run/variant
    if variant != "V0":
        params = restore(checkpoint,params)
    sha = digest(checkpoint/"weights.npz")
    adapter = Adapter(json.loads((DATA/"norm_stats.json").read_text()))
    out = run/"eval"/arm
    out.mkdir(parents=True,exist_ok=True)

    @jax.jit
    def sample(p,f,key,obs,history,extra):
        model = nnx.merge(graph,p,f)
        model.eval()
        return model.sample(key,obs,history,arm,extra)

    rows = []
    for task,(factory,old_start) in SCENES.items():
        env = factory(render=True)
        start = old_start+1000
        try:
            for i in range(scenes):
                scene = start+i
                path = out/f"{scene}.json"
                donor = start+(i+1)%scenes if arm=="V3-swap" else None
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["weights"] != sha or row["donor"] != donor:
                        raise ValueError("Stale rollout")
                    rows.append(row)
                    continue
                if donor is not None:
                    with np.load(run/"eval"/"V3"/f"{donor}.npz") as d:
                        states, sent = d["state"], d["sent"]
                tick = 0

                def policy(key,obs,history):
                    nonlocal tick
                    extra = history
                    if donor is not None:
                        end = min(10+tick,len(sent))
                        swapped = feedback_history(env,states[:end+1],sent[:end])
                        extra = tuple(jnp.asarray(x[None]) for x in swapped)
                    tick += BLOCK
                    return sample(params,fixed,key,obs,history,extra)

                row, arrays = rollout(env,scene,adapter,policy)
                row.update(task=task,scene=scene,arm=arm,weights=sha,donor=donor)
                np.savez(path.with_suffix(".npz"),**arrays)
                write_json(path,row)
                rows.append(row)
                print(arm,task,scene,row["success"],row["steps"],flush=True)
        finally:
            env.close()
    write_json(out/"results.json",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("--scenes",type=int,default=20)
    evaluate(**vars(parser.parse_args()))
