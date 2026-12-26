"""Single-host KinChord training with explicit batch/parameter sharding and sampled validation."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models.model import restore_params
from openpi.training import sharding

from .kinchord import batch, create, split
from .motion_data import digest, write
from .pilot import BASE
from .six9 import Six, inputs


def save(path,step,tree):
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp,"w",allowZip64=True) as z:
        z.comment = str(step).encode()
        for i,x in enumerate(jax.tree.leaves(tree)):
            a = np.asarray(x)
            # numpy cannot round-trip bfloat16 by dtype name.
            if str(a.dtype)=="bfloat16":
                a = a.view(np.uint16)
            with z.open(f"{i}.npy","w",force_zip64=True) as out:
                np.lib.format.write_array(out,a,allow_pickle=False)
    tmp.replace(path)


def load(path,template):
    it,structure = jax.tree.flatten(template)
    arrays = []
    with ZipFile(path) as z:
        if len(z.namelist())!=len(it):
            raise ValueError("Changed training state")
        for i,ref in enumerate(it):
            with z.open(f"{i}.npy") as src:
                arr = np.lib.format.read_array(src,allow_pickle=False)
            if str(ref.dtype)=="bfloat16" and arr.dtype==np.uint16:
                arr = arr.view(jnp.bfloat16)
            if ref.shape!=arr.shape or ref.dtype!=arr.dtype:
                raise ValueError((i,ref.shape,arr.shape))
            arrays.append(jax.device_put(arr,ref.sharding))
        return int(z.comment),structure.unflatten(arrays)


class Public:
    def __init__(self,partition):
        from .alicia_d import AliciaD
        self.partition = partition
        self.data = AliciaD("validation" if partition=="val" else partition)

    def epoch(self,seed):
        return [(int(i),) for i in np.random.default_rng(seed).permutation(len(self.data))]

    def example(self,i):
        return self.data[i]


def schedule(ds,seed,overfit):
    order = ds.epoch(seed)
    if overfit:
        order = [(name,t) for name,t in order if name.endswith("_00_0")]
        assert len(order)==(12 if hasattr(ds,"labels") else 7)*len(getattr(ds,"tasks",range(6)))
    return order


def collate(dataset,keys,layout,loads=None,physics=None):
    examples = []
    for k in keys:
        ds,k,fileset = dataset.resolve(k,loads) if hasattr(dataset,"resolve") else (dataset,k,loads)
        b = batch(ds.example(*k))
        if fileset:
            from .loads88 import attach, W
            name,t = k
            root,files = fileset
            path = root/(name+".npz")
            if digest(path)!=files[path.name]:
                raise ValueError(path)
            at = getattr(ds,"warmup",W)+t
            b = attach(b,path,at,ds.rows[name]["sha256"])
            if physics:
                from .joint89 import attach_history
                b = attach_history(b,ds,name,at,path)
                if hasattr(ds,"labels"):
                    b = ds.labels(b,name,t,path)
        examples.append(b)
    return jax.tree.map(lambda *a:jax.device_put(np.concatenate(a,axis=0),layout),*examples)


def run(args):
    if not args.tiny and jax.default_backend()!="gpu":
        raise RuntimeError("Training requires GPU, use --tiny for CPU smoke tests")
    devices = jax.device_count()
    if args.batch%devices or min(args.batch,args.steps,args.every,args.eval_batches)<1:
        raise ValueError("Use a positive global batch divisible by visible device count")
    root = args.run
    root.mkdir(parents=True,exist_ok=True)
    mesh = sharding.make_mesh(devices)
    data_layout = jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    drag = args.dataset=="drag92"
    study = args.dataset=="smooth93" or getattr(args,"windows93",False)
    physical93 = getattr(args,"physics93",None)
    shaped = getattr(args,"shape93",False)
    recovery = getattr(args,"recovery93",None)
    final94 = getattr(args,"fixed_final94",False)
    cards = getattr(args,"cards94",4)
    if hasattr(args,"cards94") and (not study or not final94 or args.tiny or devices!=cards):
        raise ValueError("The selected study94 profile must match visible GPUs")
    if final94 and (not study or args.steps%2 or args.steps%args.every or
                    getattr(args,"resume_every",0)*2!=args.steps):
        raise ValueError("Use matched paired windows with one midpoint restart and a fixed endpoint")
    if recovery and args.dataset!="smooth93":
        raise ValueError("Recovery examples require their smooth93 parent")
    paired = args.dataset in ("feedback92","smooth93") or drag
    if study and (not paired or args.batch%2):
        raise ValueError("Adjacent windows require a paired dataset and an even batch")
    if (physical93 or shaped) and not (study and getattr(args,"fair_joint32",False)):
        raise ValueError("Use --fair-joint32 with smooth93 or --windows93")
    ds_cls = Six if args.dataset=="six" or paired else Public
    if ds_cls is Public and (args.loads or args.overfit):
        raise ValueError("Simulated load files and layout probes require the six-task set")
    if args.torque_weight<0 or (args.torque_weight and not args.loads):
        raise ValueError("Torque supervision needs aligned measured or replayed intervals")
    fair = getattr(args,"fair_joint32",False)
    if fair and (not args.physics or not args.loads or args.scope!="full" or args.direct_only or
                 ds_cls is not Six or getattr(args,"pi05_base",False) or getattr(args,"control_seven",False)):
        raise ValueError("Fair joint32 requires a full six-task joint run with aligned loads")
    if fair and not args.tiny and devices!=cards:
        raise ValueError("Fair joint32 requires the configured device count")
    if paired:
        from .dataset92 import Feedback92, ROOT, DRAG_ROOT, inputs92
        if study:
            from .dataset93 import Windows93, directory, sources as sources93
        folder = Path(getattr(args,"feedback_root",directory(args.dataset) if study else DRAG_ROOT if drag else ROOT))
        if not (fair or getattr(args,"pi05_base",False)) or getattr(args,"control_seven",False):
            raise ValueError("Use --pi05-base or --fair-joint32 for feedback92")
        if fair and Path(args.loads).resolve()!=(folder/"loads").resolve():
            raise ValueError("Expected matching feedback92 load directory")
        if study:
            train,valid = (Windows93(s,folder,args.dataset) for s in ("train","val"))
            sources = sources93(folder,drag)
            if recovery:
                train.add_recovery(Path(recovery))
                sources.extend([Path(recovery)/'manifest.json',Path('route_a/recovery93.py')])
            if physical93:
                sources.append(Path(physical93))
        else:
            train,valid = Feedback92("train",folder,drag),Feedback92("val",folder,drag)
            sources = inputs92(folder,drag)
    else:
        if hasattr(args,"feedback_root"):
            raise ValueError("--feedback-root requires --dataset feedback92")
        options = {"visual_motion":False} if fair else {}
        train,valid = ds_cls("train",**options),ds_cls("val",**options)
        sources = inputs() if ds_cls is Six else [train.data.root/"manifest.json"]
    if fair:
        from .fair91 import FairJoint, SOURCES
        sources.extend(Path("route_a")/(n+".py") for n in SOURCES)
    loads = None
    if args.loads:
        root_load = Path(args.loads)
        index = root_load/"index.json"
        meta = json.loads(index.read_bytes())
        if meta["version"]!="actuator_mean_500hz_v1" or len(meta["files"])!=len(train.rows):
            raise ValueError("Incomplete simulator load data")
        loads = root_load,meta["files"]
        sources = [*sources,index,Path("route_a/loads88.py")]
    physics = getattr(args,"physics",None)
    baseline = getattr(args,"pi05_base",False)
    seven = getattr(args,"control_seven",False)
    resume_every = getattr(args,"resume_every",args.every)
    if resume_every < args.every or resume_every % args.every:
        raise ValueError("Resume cadence must be a multiple of the validation interval")
    if seven:
        if not baseline:
            raise ValueError("The matched control requires --pi05-base")
        sources.append(Path("route_a/control90.py"))
    if baseline:
        if physics or loads or args.direct_only or args.scope!="full" or ds_cls is not Six:
            raise ValueError("Use --scope full with six tasks and no additions for the pi05 baseline")
        sources.append(Path("route_a/pi05_baseline.py"))
    if physics:
        if not loads or not args.torque_weight:
            raise ValueError("Joint pretraining requires six-task loads and torque supervision")
        sources.extend([Path("route_a/"+n+".py") for n in ("joint89","dynamics","dyn_eval")])
        if not args.tiny:
            sources.extend([Path(physics),Path(physics).parent/"config.json"])
    cfg = {**vars(args),"run":str(root),"devices":devices,
           "inputs":{str(p):digest(p) for p in sources},
           "source":{p.name:digest(p) for p in [Path(__file__),Path("route_a/kinchord.py"),
                      Path("vendor/openpi/src/openpi/models/pi0.py")]},
           "base":None if args.tiny else digest(BASE/"_METADATA")}
    if (root/"config.json").exists() and cfg!=json.loads((root/"config.json").read_bytes()):
        raise ValueError("Changed run configuration, choose a fresh directory")
    write(root/"config.json",cfg)
    def log(stage,step,**info):
        out=dict(stage=stage,step=step,time=time.time(),**info)
        print(json.dumps(out,allow_nan=False),flush=True)
        write(root/"status.json",out)
    log("initializing",0)
    key = jax.random.key(args.seed)
    weights = None if args.tiny else restore_params(BASE.resolve(),restore_type=np.ndarray)
    if baseline:
        from .pi05_baseline import Pi05Baseline
        from .control90 import SevenControl
        net = (SevenControl if seven else Pi05Baseline)(key,weights,args.tiny)
    elif shaped or physical93:
        from .learn93 import SmoothJoint
        net = SmoothJoint(key,weights,args.tiny,physics,physical93,shape=shaped)
    elif fair:
        net = FairJoint(key,weights,args.tiny,physics)
    elif physics:
        from .joint89 import create_joint
        net = create_joint(key,args.scope,weights,args.tiny,physics)
    else:
        net = create(key,args.scope,weights,args.tiny)
    graph,p,frozen = split(net,args.scope)
    del net,weights
    gc.collect()
    sp,sf = sharding.fsdp_sharding((p,frozen),mesh)
    p,frozen = jax.device_put((p,frozen),(sp,sf))
    count = sum(x.size for x in jax.tree.leaves(p))
    if baseline and not args.tiny and count!=3353433872:
        raise ValueError(f"Unexpected baseline size: {count}")
    if fair and not args.tiny and count!=3398690516+sum(
            x.size for n in ("extra","fuse") if n in p for x in jax.tree.leaves(p[n])):
        raise ValueError(f"Unexpected joint32 size: {count}")
    def scale(path,_):
        keys = [getattr(k,"key",None) for k in path]
        if physics and keys[:1]==["physics"]:
            return .2
        if keys[:1]==["extra"]:
            return 1.
        if keys[:2]!=["expert","base"]:
            return 10.
        if args.scope=="full" and keys[2:3]==["PaliGemma"] and not any(str(k).endswith("_1") for k in keys):
            return .1
        return 1.
    rates = jax.tree_util.tree_map_with_path(scale,p)
    warm = min(200,args.steps//10)
    lr = optax.warmup_cosine_decay_schedule(args.lr*.1,args.lr,warm,args.steps,args.lr*.1) if warm else args.lr
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adam(lr))
    so = sharding.fsdp_sharding(jax.eval_shape(tx.init,p),mesh)
    state = p,jax.jit(tx.init,out_shardings=so)(p)
    del p
    ck = root/("midpoint94.zip" if final94 else "resume.zip")
    start = 0
    if ck.exists():
        start,state = load(ck,state)
        if final94 and start!=args.steps//2:
            raise ValueError("Unexpected midpoint checkpoint")
    log("ready",start,trainable=count,devices=devices)
    def update(state,frozen,k,b):
        p,opt = state
        def objective(p):
            model = nnx.merge(graph,p,frozen)
            return model.loss(k,b,use_joint=not args.direct_only,torque_weight=args.torque_weight)
        (loss,metrics),g = jax.value_and_grad(objective,has_aux=True)(p)
        delta,opt = tx.update(g,opt,p)
        delta = jax.tree.map(lambda d,r:d*r,delta,rates)
        p = optax.apply_updates(p,delta)
        if physics:
            metrics.update({n+"_grad":optax.global_norm(g["physics"][n]) for n in ("encoder","decoder")})
            metrics["prefix_grad"] = optax.global_norm(g["project"])
        return (p,opt),dict(loss=loss,norm=optax.global_norm(g),**metrics)
    def sample(p,frozen,k,b):
        model = nnx.merge(graph,p,frozen)
        y = model.predict(k,b.obs,b.history,b.motion,b.sensors,steps=2 if args.tiny else 10,
                          use_joint=not args.direct_only,calibrated_torque=args.torque_weight>0)
        def mae(a,b):
            return jnp.where(mask,jnp.abs(a-b).mean(-1),0.).sum()/mask.sum()
        mask = b.valid
        scores = [mae(y["actions"][...,:6],b.actions[...,:6])]
        if not baseline:
            scores.append(mae(y["velocity"],b.targets.velocity))
        if args.torque_weight:
            scores.append(mae(y["torque"],b.targets.torque))
        return jnp.stack(scores)
    train_step = jax.jit(update,donate_argnums=(0,),out_shardings=((sp,so),None))
    evaluate = jax.jit(sample)
    def check(ds,keys,step):
        metrics = []
        for j in range(min(args.eval_batches,len(keys)//args.batch)):
            b = collate(ds,keys[j*args.batch:(j+1)*args.batch],data_layout,loads,physics)
            metrics.append(np.asarray(evaluate(state[0],frozen,jax.random.fold_in(key,990000+j),b)))
        if not metrics:
            raise ValueError("Insufficient evaluation batch")
        a,*response = np.mean(metrics,axis=0)
        log("sample_"+ds.partition,step,windows=len(metrics)*args.batch,
            normalized_joint_mae=float(a),velocity_mae_rad_s=float(response[0]) if response else None,
            actuator_mae_nm=float(response[1]) if len(response)>1 else None)
        return float(a)
    with sharding.set_mesh(mesh):
        val_keys = valid.epoch(998)
        if final94:
            from .queue94 import validation_keys
            val_keys = validation_keys(val_keys,args.eval_batches*args.batch)
        probe = schedule(train,args.seed,args.overfit)
        if not start:
            check(valid,val_keys,0)
            if args.overfit:
                check(train,probe,0)
        order,epoch = probe,0
        pause_at = int(os.environ.get("KINCHORD_PAUSE_AT", "0"))
        t = time.monotonic()
        for i in range(start,args.steps):
            if (root/"STOP").exists():
                log("stopped",i)
                return
            if pause_at and time.time() >= pause_at:
                if i > start and not final94:
                    save(ck,i,state)
                log("PAUSED",i,checkpoint=str(ck) if ck.exists() else None)
                return
            keys = []
            for n in range(i*args.batch,(i+1)*args.batch):
                e,j = divmod(n,len(order))
                if e!=epoch:
                    epoch,order = e,schedule(train,args.seed+e,args.overfit)
                keys.append(order[j])
            b = collate(train,keys,data_layout,loads,physics)
            state,metrics = train_step(state,frozen,jax.random.fold_in(key,i),b)
            step = i+1
            if step<=3 or step%25==0 or step==args.steps:
                m = {k:float(v) for k,v in metrics.items()}
                if not np.isfinite(list(m.values())).all():
                    raise FloatingPointError(m)
                log("training",step,elapsed=time.monotonic()-t,**m)
            if step%args.every==0 or step==args.steps or step==100:
                if args.overfit:
                    check(train,probe,step)
                score = check(valid,val_keys,step)
                best = root/"best.json"
                if final94:
                    if not np.isfinite(score):
                        raise FloatingPointError("Non-finite sample validation")
                    if step==resume_every:
                        save(ck,step,state)
                    if step==args.steps:
                        save(root/"best.zip",step,state[0])
                        write(best,dict(step=step,normalized_joint_mae=score,selection="fixed_final"))
                    continue
                if not best.exists() or score<json.loads(best.read_bytes())["normalized_joint_mae"]:
                    save(root/"best.zip",step,state[0])
                    write(best,dict(step=step,normalized_joint_mae=score))
                if step%resume_every==0 or step==args.steps:
                    save(ck,step,state)
    log("DONE",args.steps,checkpoint=str(root/"best.zip" if final94 else ck))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--scope",choices=["joint","full"],default="joint")
    parser.add_argument("--seed",type=int,default=8801)
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--every",type=int,default=500)
    parser.add_argument("--eval-batches",type=int,default=6)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--lr",type=float,default=1e-5)
    parser.add_argument("--tiny",action="store_true")
    parser.add_argument("--overfit",action="store_true")
    parser.add_argument("--direct-only",action="store_true")
    parser.add_argument("--dataset",choices=["six","alicia-d","feedback92","drag92","smooth93"],default="six")
    parser.add_argument("--windows93",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--fixed-final94",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--cards94",type=int,choices=(3,4),default=argparse.SUPPRESS)
    parser.add_argument("--shape93",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--physics93",default=argparse.SUPPRESS)
    parser.add_argument("--recovery93",default=argparse.SUPPRESS)
    parser.add_argument("--feedback-root",default=argparse.SUPPRESS)
    parser.add_argument("--loads",help="Directory created by route_a.loads88")
    parser.add_argument("--torque-weight",type=float,default=0.)
    parser.add_argument("--physics",help="KinChord Base best.msgpack for multimodal training")
    parser.add_argument("--pi05-base",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--control-seven",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--fair-joint32",action="store_true",default=argparse.SUPPRESS)
    parser.add_argument("--resume-every",type=int,default=argparse.SUPPRESS)
    run(parser.parse_args())
