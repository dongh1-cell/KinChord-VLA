"""Single-GPU F. Original train88 setup, layer rates and sampled validation."""
from cpu98 import step_one,cast,coeff
import guard98, sys, dataclasses, hashlib
from verify98 import PHYS, require, read, save as record, REF, quick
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

from route_a.kinchord import batch, create, split
from route_a.motion_data import digest, write
from route_a.pilot import BASE
from route_a.six9 import Six, inputs



from route_a.train88 import collate, schedule, save, Public
from route_a.queue94 import validation_keys, profile
from openpi.models import gemma
def run(side, target):
    guard98.acquire()
    quick()
    plan=profile('F',4)
    require(plan==REF['plans']['4']['F']==read('logs/verified.json')['plan'],'unverified F')
    plan.update(cards94=1,physics=PHYS[side])
    args=argparse.Namespace(run=Path('runs')/side/'full',
                            tiny=False,overfit=False,direct_only=False,**plan)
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
        from route_a.dataset92 import Feedback92, ROOT, DRAG_ROOT, inputs92
        if study:
            from route_a.dataset93 import Windows93, directory, sources as sources93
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
        from route_a.fair91 import FairJoint, SOURCES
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
           "source":{p.name:digest(p) for p in [Path(__file__),Path("stream98.py"),Path("adam98.cpp"),Path("cpu98.py"),Path("route_a/train88.py"),Path("route_a/kinchord.py"),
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
        from route_a.pi05_baseline import Pi05Baseline
        from route_a.control90 import SevenControl
        net = (SevenControl if seven else Pi05Baseline)(key,weights,args.tiny)
    elif shaped or physical93:
        from route_a.learn93 import SmoothJoint
        from route_a import pi05_baseline
        production_loader=pi05_baseline.materialize
        def host_backbone(*a,**kw):
            with jax.default_device(jax.devices("cpu")[0]):
                return production_loader(*a,**kw)
        pi05_baseline.materialize=host_backbone
        net = SmoothJoint(key,weights,args.tiny,physics,physical93,shape=shaped)
        pi05_baseline.materialize=production_loader
    elif fair:
        net = FairJoint(key,weights,args.tiny,physics)
    elif physics:
        from route_a.joint89 import create_joint
        net = create_joint(key,args.scope,weights,args.tiny,physics)
    else:
        net = create(key,args.scope,weights,args.tiny)
    graph,p,frozen = split(net,args.scope)
    del net,weights
    gc.collect()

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

    require(count==3398749865 and not jax.tree.leaves(frozen),'wrong F size')
    dev=jax.devices()[0]
    pairs,tree=jax.tree_util.tree_flatten_with_path(p)
    rates=jax.tree.leaves(rates)
    labels=[jax.tree_util.keystr(q) for q,a in pairs]
    require(all(a.dtype==jnp.float32 for q,a in pairs),'non-FP32 master')
    log("materialized",0)
    master=[np.array(np.asarray(a),copy=True,order='C') for q,a in pairs]
    del p,pairs
    gc.collect()
    # Gemma uses bf16 matmul weights already. No bf16 rounding of Adam or the master.
    bf=[('llm' in s and 'layers' in s and any("['"+x+"']" in s for x in ('w','gating_einsum','linear'))) for s in labels]
    emb,=[i for i,s in enumerate(labels) if 'input_embedding' in s]
    base_embed=master[emb]
    cap=4096
    ids=[]
    lookup=np.full(len(base_embed),-1,np.int32)
    master[emb]=np.zeros((cap,base_embed.shape[1]),np.float32)
    # This policy only uses encode. Rows never accessed have exactly zero Adam moments.
    original=gemma.Embedder.setup
    def subset(module):
        if module.has_variable('params','input_embedding'):
            module.input_embedding_table=module.get_variable('params','input_embedding')
        else:
            original(module)
    gemma.Embedder.setup=subset
    def remap(batch):
        tok=np.asarray(batch.obs.tokenized_prompt)
        for i in np.unique(tok):
            if lookup[i]<0:
                require(len(ids)<cap,'embedding slots')
                lookup[i]=len(ids)
                master[emb][len(ids)]=base_embed[i]
                ids.append(int(i))
        return batch._replace(obs=dataclasses.replace(batch.obs,tokenized_prompt=jax.device_put(lookup[tok],data_layout)))
    def gpu_copy():
        return tree.unflatten([jax.device_put(cast(x) if use else x,dev) for x,use in zip(master,bf)])
    def backward(p,k,b):
        def objective(p):
            model=nnx.merge(graph,p,frozen)
            return model.loss(k,b,use_joint=True,torque_weight=args.torque_weight)
        (loss,metrics),g=jax.value_and_grad(objective,has_aux=True)(p)
        def norm(v):
            return optax.global_norm(jax.tree.map(lambda a:a.astype(jnp.float32),v))
        metrics.update({n+"_grad":norm(g["physics"][n]) for n in ("encoder","decoder")})
        metrics.update(prefix_grad=norm(g['project']),backbone_grad=norm(g['expert']))
        return g,dict(loss=loss,norm=norm(g),**metrics)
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

    log('loaded',0,trainable=count,bf16_matmuls=sum(x.size for u,x in zip(bf,master) if u),embed=list(base_embed.shape))
    guard98.check(True)
    grad=jax.jit(backward,donate_argnums=(0,))
    sample_jit=jax.jit(sample)
    order=schedule(train,args.seed,False)
    val_keys=validation_keys(valid.epoch(998),args.batch*args.eval_batches)
    require(len(order)==23040 and len(val_keys)==240,'unexpected F windows')
    def fetch(ds,k):
        return remap(collate(ds,k,data_layout,loads,physics))
    def peak():
        return round(dev.memory_stats()['peak_bytes_in_use']/2**30,3)
    def compile_grad(batch):
        sig=tree.unflatten([jax.ShapeDtypeStruct(a.shape,jnp.bfloat16 if u else a.dtype) for a,u in zip(master,bf)])
        log('compiling',0)
        from openpi.shared.array_typing import disable_typechecking
        with disable_typechecking():
            exe=grad.lower(sig,jax.random.fold_in(key,0),batch).compile()
        ma=exe.memory_analysis()
        stats={k:round(getattr(ma,k+'_size_in_bytes')/2**30,3) for k in ('argument','temp','output','alias')}
        log('compiled',0,GiB=stats)
        guard98.check(True)
        return exe

    vecs=[np.zeros_like(a) for a in master]
    moms=[np.zeros_like(a) for a in master]
    def arrays():
        for group in (master,vecs,moms):
            yield from group
    def blocks():
        for x in arrays():
            buf=memoryview(x).cast('B')
            for i in range(0,len(buf),64*2**20):
                yield buf[i:i+64*2**20]
    stamp=digest(root/'config.json')
    last_saved=0
    def checkpoint(n):
        nonlocal last_saved
        if n<=last_saved:return
        log('saving',n)
        path=root/'restart98.bin'
        part=path.with_suffix('.incomplete')
        meta=dict(step=n,config=stamp,ids=ids,paths=labels)
        with part.open('wb',buffering=0) as out:
            header=json.dumps(meta,allow_nan=False).encode()+b'\n'
            require(out.write(header)==len(header),'header')
            for block in blocks():
                while block:
                    count=out.write(block)
                    require(count and count>0,'checkpoint write')
                    block=block[count:]
            os.fsync(out.fileno())
        part.replace(path)
        record(root/'restart98.json',dict(step=n,config=stamp,bytes=path.stat().st_size))
        last_saved=n
        log('saved',n)
    restart=root/'restart98.bin'
    if restart.exists():
        with restart.open('rb') as f:
            meta=json.loads(f.readline())
            require(meta['config']==stamp and meta['paths']==labels,'checkpoint mismatch')
            ids.extend(meta['ids'])
            lookup[ids]=np.arange(len(ids))
            last_saved=meta['step']
            for block in blocks():
                require(f.readinto(block)==len(block),'checkpoint read')
            require(not f.read(1),'unexpected tail')
        log('restored',last_saved)
    def validate(n):
        guard98.check(True)
        log('validating',n)
        batches=[]
        for i in range(0,len(val_keys),args.batch):
            batches.append(fetch(valid,val_keys[i:i+args.batch]))
        gpu=gpu_copy()
        scores=[]
        for i,b in enumerate(batches):
            guard98.check()
            scores.append(np.asarray(sample_jit(gpu,frozen,jax.random.fold_in(key,990000+i),b)))
        a,v,tau=map(float,np.mean(scores,axis=0))
        require(np.isfinite(scores).all(),'non-finite validation')
        out=dict(windows=len(val_keys),normalized_joint_mae=a,velocity_mae_rad_s=v,actuator_mae_nm=tau)
        record(root/f'val_{n:05d}.json',dict(step=n,**out))
        log('sample_val',n,**out)
        return a
    @jax.jit
    def schedule_rate(i):
        return lr(i)
    from stream98 import Stream
    stream=Stream()
    def update(exe,i,b):
        t=time.monotonic()
        rate=float(schedule_rate(i))
        gpu=gpu_copy()
        g,metrics=exe(gpu,jax.random.fold_in(key,i),b)
        m={k:float(z) for k,z in metrics.items()}
        require(np.isfinite(list(m.values())).all(),m)
        if i==0:
            for k in ('encoder_grad','decoder_grad','backbone_grad','prefix_grad'):
                require(m[k]>0,k)
        jax.block_until_ready(g)
        ts=time.monotonic()
        leaves=jax.tree.leaves(g)
        require(len(leaves)==len(master),'gradient leaves')

        h=coeff(i+1,m['norm'],rate)
        for p,mu,nu,y,s in zip(master,vecs,moms,leaves,rates):
            stream.update(p,mu,nu,y,h,s)
        return dict(**m,lr=rate,forward_backward=ts-t,host_update=time.monotonic()-ts)
    def finish(n):
        score=read(root/f'val_{n:05d}.json')['normalized_joint_mae']
        base_embed[ids]=master[emb][:len(ids)]
        full=list(master)
        full[emb]=base_embed
        require(sum(a.size for a in full)==count,'size after restore')
        save(root/'best.zip',n,tree.unflatten(full))
        record(root/'best.json',dict(step=n,normalized_joint_mae=score,selection='fixed_final'))
        log('DONE',n,checkpoint=str(root/'best.zip'))
    def loop():
        nonlocal order
        n=last_saved
        epoch=0
        try:
            if (n==0 or n==100 or n%args.every==0) and not (root/f'val_{n:05d}.json').exists():
                validate(n)
            if n<target:
                exe=compile_grad(fetch(train,order[:args.batch]))
            t0=time.monotonic()
            t=t0
            for i in range(n,target):
                guard98.check()
                e,j=divmod(i*args.batch,len(order))
                if epoch!=e:
                    epoch=e
                    order=schedule(train,args.seed+epoch,False)
                keys=order[j:j+args.batch]
                b=fetch(train,keys)
                m=update(exe,i,b)
                n=i+1
                if n<=5 or n%20==0 or n==target or n<=last_saved+2:
                    log('training',n,seconds=time.monotonic()-t,peakGiB=peak(),
                        tokens=len(ids),batch_hash=hashlib.sha256(repr(keys).encode()).hexdigest()[:16],**m)
                if n==100 or n%args.every==0:
                    validate(n)
                if n==target or n%1440==0 or n==100:
                    checkpoint(n)
                t=time.monotonic()
            if n==args.steps:
                finish(n)
            else:
                log('round',n)
        except RuntimeError as exc:
            if not str(exc).startswith('YIELD '):raise
            log('yielding',n,why=str(exc))
            checkpoint(n)
            log('paused',n,why=str(exc))
            raise SystemExit(75)
    try:
        with sharding.set_mesh(mesh):
            loop()
    finally:
        stream.close()

if __name__=='__main__':
    side=sys.argv[1]
    target=int(sys.argv[2])
    require(0<target<=34560 and side in PHYS,'requested schedule')
    run(side,target)
