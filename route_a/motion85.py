"""Phase 8.5. Frozen V1, one visual motion token, matched data-scale controls."""
import argparse
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax

from .closed_loop import rollout
from .environment import AliciaMPickPlaceEnv
from .inputs import Adapter
from .motion_data import ROOT, SEEDS, STEPS, digest, plan, validation, visual_delta, write
from .motion_protocol import ARMS, SCENES, SOURCE, V1_HASH, V1_DATA, audit, example, protocol, read, speed
from .moving import MovingTrayEnv
from .pilot import DATA, load, save
from .prefix import setup, restore, SOURCE as D_FOLDER


def init_projection(seed, width):
    a,b=jax.random.split(jax.random.key(seed))
    return dict(w=jax.random.normal(a,(4,128))*.5, b=jnp.zeros(128),
                out=jax.random.normal(b,(128,width))/128**.5, bias=jnp.zeros(width))


def prefix(p,x,enabled=True):
    token=jnp.tanh(x@p["w"]+p["b"])@p["out"]+p["bias"]
    # Keep the final six slots reserved for future joint-token experiments.
    mask=jnp.pad((x[:,2:3]>0)&jnp.asarray(enabled),((0,0),(0,6)))
    return jnp.pad(token[:,None,:],((0,0),(0,6),(0,0))),mask,"reserved"


def restore_expert():
    cfg=read(SOURCE/"V1/config.json")
    if cfg["source"]!=digest(D_FOLDER/"weights.npz") or cfg["dataset"]!=V1_DATA or cfg["quick"]:
        raise ValueError("V1 source mismatch")
    if digest(DATA/"manifest.json")!=V1_DATA or digest(SOURCE/"V1/weights.npz")!=V1_HASH:
        raise ValueError("Wrong V1 checkpoint or data")
    if digest(DATA/"norm_stats.json")!=read(DATA/"manifest.json")["norm_sha256"]:
        raise ValueError("Normalization mismatch")
    graph,initial,frozen=setup(SOURCE,"V1")
    model=nnx.merge(graph,restore(SOURCE/"V1",initial),frozen)
    model.eval()
    return nnx.split(model.expert)


class Trial:
    def __init__(self,run):
        self.run=run
        self.adapter=Adapter(read(DATA/"norm_stats.json"))
        graph,self.frozen=restore_expert()
        self.tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(
            optax.warmup_cosine_decay_schedule(1e-5,1e-4,60,STEPS,1e-5),weight_decay=1e-4))
        def loss(p,f,key,batch):
            obs,a,h,y,mask,x=batch
            return nnx.merge(graph,f).loss(key,obs,a,h,y,mask,metrics=True,train=False,
                                           extra_prefix=prefix(p,x))
        def infer(p,f,key,obs,h,x,enabled):
            return nnx.merge(graph,f).sample(key,obs,h,extra_prefix=prefix(p,x,enabled))
        def baseline(f,key,obs,h):
            return nnx.merge(graph,f).sample(key,obs,h)
        def update(state,grads):
            p,opt=state
            g=jax.tree.map(lambda *xs:sum(xs)/len(xs),*grads)
            updates,opt=self.tx.update(g,opt,p)
            return (optax.apply_updates(p,updates),opt),optax.global_norm(g)
        self.gradient=jax.jit(jax.value_and_grad(loss,has_aux=True))
        self.update=jax.jit(update)
        self.validate=jax.jit(loss)
        self.sample=jax.jit(infer)
        self.baseline=jax.jit(baseline)

    def status(self,stage,**info):
        row=dict(stage=stage,**info)
        print(json.dumps(row,allow_nan=False),flush=True)
        write(self.run/"status.json",row)

    def preflight(self):
        p=init_projection(SEEDS[0],2048)
        obs,_,h,_,_,x=example(self.adapter,("moving",210000,12),"real")
        k=jax.random.key(42)
        ref=self.baseline(self.frozen,k,obs,h)
        def pred(delta,enabled):
            return self.sample(p,self.frozen,k,obs,h,delta,enabled)
        masked=pred(x,False)
        live=pred(x,True)
        blank=pred(np.array([[0.,0.,1.,1.]],np.float32),True)
        err=float(jnp.max(jnp.abs(ref-masked)))
        effect=float(jnp.max(jnp.abs(live[...,:7]-blank[...,:7])))
        if not (err<=1e-5 and np.isfinite(effect) and effect>1e-5):
            raise ValueError(f"Motion preflight failed {err}, {effect}")
        # Exercise the exact online history, camera and policy path before a long run.
        env=MovingTrayEnv(render=True)
        seen=[]
        def probe(key,obs,h,x):
            seen.append(x.tolist())
            return self.sample(p,self.frozen,key,obs,h,x[None],False)
        try:
            row,arrays=rollout(env,92402,self.adapter,probe,motion=visual_delta)
            assert len(seen)>=3 and seen[0]==[0.,0.,0.,0.] and seen[1][0]<0
            assert arrays["state"].shape[0]==row["steps"]+11
        finally:
            env.close()
        self.status("preflight",masked_max=err,delta_effect=effect)
        write(self.run/"preflight.json",dict(masked_max=err,delta_effect=effect,
              count=sum(x.size for x in p.values()),device=jax.devices()[0].device_kind,
              online_probe_steps=row["steps"],online_delta12=seen[1]))
        self.baseline.clear_cache()

    def training_inputs(self,arm,seed):
        return plan(seed,arm.startswith("L")),init_projection(seed,2048)

    def check_weights(self,arm,p,init):
        assert not np.array_equal(p["out"],init["out"])

    def train(self,arm,seed):
        folder=self.run/f"{arm}_{seed}"
        folder.mkdir(exist_ok=True)
        mode="real" if arm.endswith("1") else "zero"
        keys,init=self.training_inputs(arm,seed)
        cfg=dict(arm=arm,seed=seed,steps=STEPS,mode=mode,protocol=digest(self.run/"protocol.json"))
        if (folder/"config.json").exists() and read(folder/"config.json")!=cfg:
            raise ValueError("Changed training protocol")
        write(folder/"config.json",cfg)
        if (folder/"trained.json").exists():
            return restore(folder,init)
        self.status("compile/train",arm=arm,seed=seed)
        resume=folder/"resume.npz"
        state=init,self.tx.init(init)
        start=0
        if resume.exists():
            start,state=load(resume,state)
        begin=time.monotonic()
        for step in range(start+1,STEPS+1):
            grads,stats=[],[]
            for idx in range(4*step-4,4*step):
                batch=example(self.adapter,keys[idx],mode)
                key=jax.random.fold_in(jax.random.key(seed),idx)
                (loss,metrics),g=self.gradient(state[0],self.frozen,key,batch)
                grads.append(g)
                stats.append(dict(loss=loss,**metrics))
            state,norm=self.update(state,grads)
            if step<=3 or step%25==0 or step==start+1:
                metrics={k:float(np.mean([float(s[k]) for s in stats])) for k in stats[0]}
                row=dict(arm=arm,seed=seed,step=step,gradient=float(norm),**metrics,
                         seconds=round(time.monotonic()-begin,2),
                         peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"))
                if step==1 and not float(norm)>0:
                    raise ValueError("No projection gradient")
                self.status("training",**row)
                with (folder/"progress.jsonl").open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
            if step==25 or step%50==0:
                save(resume,step,state)
                print("saved",arm,seed,step,flush=True)
        save(folder/"weights.npz",STEPS,state[0])
        n,p=load(folder/"weights.npz",init)
        assert n==STEPS and all(jax.tree.leaves(jax.tree.map(np.array_equal,p,state[0])))
        self.check_weights(arm,p,init)
        self.status("validation",arm=arm,seed=seed)
        sums={}
        total=0
        for j,k in enumerate(validation()):
            batch=example(self.adapter,k,mode)
            _,stats=self.validate(p,self.frozen,jax.random.key(j),batch)
            weight=int(batch[4].sum())
            for metric,v in stats.items():
                sums[metric]=sums.get(metric,0.)+weight*float(v)
            total+=weight
        receipt=dict(step=STEPS,windows=len(validation()),sha256=digest(folder/"weights.npz"),
                     validation={k:x/total for k,x in sums.items()})
        write(folder/"trained.json",receipt)
        self.status("trained",arm=arm,seed=seed,**receipt)
        return p

    def evaluate(self,arm,seed,p):
        from .motion_report import summarize
        enabled=arm!="V1"
        name=f"{arm}_{seed}" if enabled else arm
        mode="real" if arm.removesuffix("-off").endswith("1") else "zero"
        folder=self.run/"eval"/name
        folder.mkdir(parents=True,exist_ok=True)
        trained=self.run/f"{arm.split('-')[0]}_{seed}"
        sha=digest(trained/"weights.npz") if enabled else V1_HASH
        self.status("evaluation",arm=name)
        rows=[]
        for task,env_type in [("static",AliciaMPickPlaceEnv),("moving",MotionScene)]:
            env=env_type(render=True)
            try:
                for scene,split in SCENES.items():
                    if (task=="static")!=(split=="static"):
                        continue
                    path=folder/f"{scene}.json"
                    if path.exists():
                        row=read(path)
                        assert row["weights"]==sha and row["scene"]==scene and row["arm"]==name
                        rows.append(row)
                        continue
                    observed=[]
                    def motion(old,new,available):
                        x=visual_delta(old,new,available,mode)
                        observed.append(x.tolist())
                        return x
                    def policy(key,obs,h,x):
                        return self.sample(p,self.frozen,key,obs,h,x[None],enabled)
                    row,d=rollout(env,scene,self.adapter,policy,motion=motion)
                    def tcp(t):
                        scratch=mujoco.MjData(env.model)
                        scratch.qpos[:6]=d["state"][10+t,:6]
                        mujoco.mj_fwdPosition(env.model,scratch)
                        return scratch.site_xpos[env.site_id].copy()
                    gap=np.flatnonzero(d["sent"][10:,6]<500)
                    close=int(gap[0])+1 if len(gap) else None
                    dx=float(tcp(24)[0]-tcp(12)[0])
                    cube_dx=float(d["cube"][24,0]-d["cube"][12,0])
                    row.update(arm=name,weights=sha,task=split,speed=speed(scene),close=close,
                               gap_mm=float(np.linalg.norm(tcp(close)[:2]-d["cube"][close,:2])*1000) if close else None,
                               dx=dx,cube_dx=cube_dx,opposite=bool(dx*cube_dx<0) if split!="static" else None,
                               delta12=observed[1])
                    np.savez(path.with_suffix(".npz"),**d,motion=np.array(observed))
                    write(path,row)
                    rows.append(row)
                    if len(rows)%20==0 or len(rows)==1:
                        self.status("evaluation",arm=name,scenes=len(rows),success=sum(x["success"] for x in rows))
            finally:
                env.close()
                del env
        assert len(rows)==len(SCENES)
        write(folder/"results.json",rows)
        getattr(self,"report",summarize)(self.run)


class MotionScene(MovingTrayEnv):
    def reset(self,seed,*,history=0):
        obs=super().reset(seed,history=history)
        self.velocity=speed(seed)
        return obs


def main(run):
    from .motion_report import summarize
    assert jax.default_backend()=="gpu" and mujoco.__version__=="2.3.7"
    cfg=protocol()
    # JSON object keys are strings on disk.
    if (run/"protocol.json").exists() and read(run/"protocol.json")!=json.loads(json.dumps(cfg)):
        raise ValueError("Protocol changed")
    write(run/"protocol.json",cfg)
    print("checking data",flush=True)
    write(run/"audit.json",audit())
    model=Trial(run)
    model.preflight()
    for seed in SEEDS:
        params={arm:model.train(arm,seed) for arm in ARMS}
        if seed==SEEDS[0]:
            model.evaluate("V1",seed,params["L1"])
        for arm in ARMS:
            model.evaluate(arm,seed,params[arm])
        model.evaluate("L1-zero",seed,params["L1"])
    assert summarize(run)["complete"]
    model.status("DONE")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    main(**vars(parser.parse_args()))
