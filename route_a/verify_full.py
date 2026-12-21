"""Phase 1/2: check real weights against the upstream pi05 forward and sampling paths."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models.model import restore_params

from .checkpoint import init, materialize, trainable
from .inputs import Adapter
from .model import config, RouteA


def reference_class(path):
    spec = importlib.util.spec_from_file_location("upstream_pi0", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Pi0


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def compare(x, y):
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    delta = np.abs(x-y)
    return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                equal=bool(np.array_equal(x,y)), passed=bool(np.allclose(x,y,atol=1e-5,rtol=1e-5)))


def main():
    p = argparse.ArgumentParser()
    for arg in ("params","upstream","demo","audit","out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    key = jax.random.key(42)
    info = {"device":str(jax.devices()[0].device_kind),"jax":jax.__version__,
            "upstream_sha256":hashlib.sha256(args.upstream.read_bytes()).hexdigest(),
            "seeds":[42,103,271], "denoise_steps":10, "cases":[]}
    for path in (args.demo,args.audit,args.params/"_METADATA"):
        info[path.name+"_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print("device", info["device"], "restoring", args.params, flush=True)
    # Read each array once. The original reference and Route A share immutable base weights.
    host = restore_params(args.params.resolve(), restore_type=np.ndarray)
    info["checkpoint_tensors"] = len(flatten_dict(host))
    info["checkpoint_params"] = count(host)
    assert info["checkpoint_tensors"] == 51 and info["checkpoint_params"] == 3353433872
    params = jax.device_put(host)
    jax.block_until_ready(params)
    del host
    ref_type = reference_class(args.upstream)
    cfg = config()
    vanilla = replace(cfg, paligemma_variant="gemma_2b",action_expert_variant="gemma_300m")
    ref = materialize(lambda k: ref_type(vanilla,nnx.Rngs(k)),key,params)
    plain = RouteA(materialize(vanilla.create, key, params), vanilla, "D", jax.random.split(key)[1])
    plain.eval()
    net = init(key,"D",params)
    # Run the original source also with exactly the same LoRA tree.
    matched = materialize(lambda k: ref_type(cfg,nnx.Rngs(k)),key,nnx.state(net.base).to_pure_dict())
    ref.eval()
    matched.eval()
    net.eval()
    tuning = nnx.state(net,nnx.All(nnx.Param,trainable))
    info.update(total=count(nnx.state(net,nnx.Param)),trainable=count(tuning),
                groups={k:count(v) for k,v in tuning.items()},gate=float(net.physics.gate.value))
    assert info["total"]==3403592855 and info["groups"]==dict(base=49987584,physics=165249,response=6150)
    assert info["gate"] == 0
    # Compare loaded values on device, not just tensor shapes.
    frozen = flatten_dict(nnx.state(net.base).to_pure_dict())
    b = [v for k,v in frozen.items() if k[-1].endswith("lora_b")]
    info["zero_lora_b"] = sum(int(jnp.all(v==0)) for v in b)
    assert info["zero_lora_b"] == len(b) == 10
    check = [jnp.isfinite(v).all() & jnp.array_equal(frozen[k], v) for k,v in flatten_dict(params).items()]
    info["verified_tensors"] = int(jnp.stack(check).sum())
    assert info["verified_tensors"] == 51
    info["load_and_check_s"] = round(time.monotonic()-start,2)
    print("phase 1",info,flush=True)
    adapter = Adapter(json.loads(args.audit.read_text()))
    # Pass the immutable parameter tree as JIT input only. Returning NNX module
    # mutations would duplicate several GiB of frozen weights on the device.
    def readonly(model, fn):
        graph = nnx.graphdef(model)
        @jax.jit
        def apply(state, *args):
            return fn(nnx.merge(graph, state), *args)
        return lambda *args: apply(nnx.state(model), *args)

    def reference(m, rng, obs, acts, noise):
        return m.compute_loss(rng,obs,acts,train=False),m.sample_actions(rng,obs,noise=noise,num_steps=10)

    def route(m,rng,obs,acts,hist,noise):
        cond = m.condition(hist)
        fm,hidden,_ = m.base.compute_loss(rng,obs,acts,train=False,condition=cond,return_hidden=True)
        return fm,m.sample(rng,obs,hist,noise=noise,num_steps=10),m.response(hidden.astype(jnp.float32))

    ref_run, matched_run, run = readonly(ref,reference), readonly(matched,reference), readonly(net,route)
    plain_run = readonly(plain,route)
    with np.load(args.demo) as data:
        for t,seed in zip((0,32,68),info["seeds"],strict=True):
            obs,actions,hist,velocity,mask = adapter.example(data,t)
            assert mask.all()
            rng, nk = jax.random.split(jax.random.key(seed))
            noise = jax.random.normal(nk,actions.shape)
            original = ref_run(rng,obs,actions,noise)
            plain_fm, plain_action, _ = plain_run(rng,obs,actions,hist,noise)
            with_lora = matched_run(rng,obs,actions,noise)
            fm,action,response = run(rng,obs,actions,hist,noise)
            assert action.shape == (1,20,32) and response.shape == (1,20,6)
            assert np.isfinite(response).all()
            case = {"anchor":t,"seed":seed,"response_rms":float(jnp.sqrt(jnp.mean(response**2))),
                    "fm_mean":float(fm.mean()),"token_count":int(obs.tokenized_prompt_mask.sum())}
            # Test changes to Route A at fixed LoRA topology. Also retain the
            # separate upstream-only comparison across numerical graphs.
            for name,(loss,out),loss2,out2 in [
                    ("without_lora",original,plain_fm,plain_action),
                    ("matched",with_lora,fm,action),
                    ("upstream_lora_vs_plain",original,*with_lora)]:
                case[name] = dict(flow_loss=compare(loss,loss2),sample=compare(out,out2),
                                  physical=compare(adapter.decode(out,data["state"][t]),
                                                   adapter.decode(out2,data["state"][t])))
            net.physics.gate.value = jnp.array(0.2)
            _,active,_ = run(rng,obs,actions,hist,noise)
            case["open_gate_delta"] = compare(action[...,:7],active[...,:7])["max_abs"]
            net.physics.gate.value = jnp.array(0.)
            info["cases"].append(case)
            print(case,flush=True)
    info["passed"] = all(c["open_gate_delta"]>1e-5 and all(
        test["passed"] for method in ("without_lora","matched") for test in c[method].values())
        for c in info["cases"])
    info["elapsed_s"] = round(time.monotonic()-start,2)
    info["memory_stats"] = jax.devices()[0].memory_stats()
    args.out.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print("passed",info["passed"],"seconds",info["elapsed_s"],flush=True)
    if not info["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
