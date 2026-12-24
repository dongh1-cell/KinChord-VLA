"""Single-host overnight queue. Run in the staged workspace with an absolute output root."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from route_a.report90 import report, summarize


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for part in iter(lambda:src.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(ref):
    for name,value in dict(steps=33600,batch=4,scope="full",dataset="six",seed=8801,
                           lr=1e-5,every=3360,eval_batches=30,devices=4,tiny=False,overfit=False).items():
        if ref[name]!=value:
            raise ValueError(name)
    paths = dict(ref["inputs"])
    paths["vendor/openpi/src/openpi/models/pi0.py"]=ref["source"]["pi0.py"]
    paths["route_a/kinchord.py"]=ref["source"]["kinchord.py"]
    paths["weights/pi05_base/params/_METADATA"]=ref["base"]
    for path,digest in paths.items():
        if sha(path)!=digest:
            raise ValueError(path)


def queue(root, deadline, phase):
    parent = root.parent
    base = parent/"pi05base01/full"
    joint = parent/"joint02/full"
    ref = read(joint/"config.json")
    check(ref)
    check(read(base/"config.json"))
    if any(read(p/"status.json")["stage"]!="DONE" for p in (base,joint)):
        raise ValueError("Incomplete historical run")
    def event(stage, **kw):
        d = dict(stage=stage,at=datetime.now().astimezone().isoformat(),**kw)
        print(json.dumps(d),flush=True)
        tmp = root/"queue.tmp"
        tmp.write_text(json.dumps(d,indent=2))
        tmp.replace(root/"queue.json")

    def execute(kind, name, job, args):
        if (root/"STOP").exists() or (job/"STOP").exists():
            event("STOP",name=name)
            sys.exit(4)
        event("RUNNING",name=name,kind=kind)
        with (root/(name+".log")).open("a") as log:
            proc = subprocess.run(["bash","scripts/guard90.sh",root,kind,job,*args],
                                  stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            event("YIELDED" if proc.returncode==4 else "FAILED",name=name,code=proc.returncode)
            sys.exit(proc.returncode)

    def train(name,seed,variant):
        folder = root/name/"full"
        status = folder/"status.json"
        if status.exists() and read(status)["stage"]=="DONE":
            if read(status)["step"]!=33600 or not (folder/"best.zip").exists():
                raise ValueError(name)
            return folder
        if time.time() > deadline - 1800:
            event("DEFERRED",name=name)
            return None
        if (folder/"config.json").exists() and not (folder/"resume.zip").exists():
            raise RuntimeError(f"Inspect {folder} before fresh training")
        args = ["--scope","full","--steps","33600","--batch","4","--lr","0.00001",
                "--seed",str(seed),"--every","3360","--eval-batches","30","--resume-every","10080"]
        if variant=="joint":
            args.extend(["--physics",ref["physics"],"--loads",ref["loads"],"--torque-weight","0.03"])
        else:
            args.append("--pi05-base")
            if variant=="seven":
                args.append("--control-seven")
        execute("train",name,folder,args)
        state = read(status)
        if state["stage"]=="PAUSED":
            event("PAUSED",name=name,step=state["step"])
            sys.exit(0)
        if state["stage"]!="DONE" or state["step"]!=33600:
            raise ValueError(state)
        event("TRAINED",name=name,best=read(folder/"best.json"))
        return folder

    def evaluate(name,model,mode="intact",seed=8801,split="val"):
        dest = root/name
        if not (dest/"results.json").exists():
            if time.time() > deadline - 420:
                event("DEFERRED",name=name)
                return
            execute("eval",name,dest,[model,"--mode",mode,"--rollout-seed",str(seed),"--partition",split])
        protocol = read(dest/"protocol.json")
        if (protocol["config"],protocol["mode"],protocol["partition"],protocol["rollout_seed"])!=(
                sha(model/"config.json"),mode,split,seed):
            raise ValueError(name)
        stats = summarize(dest,split)
        if stats["weights"]!=protocol["weights"] or stats["step"]!=read(model/"best.json")["step"]:
            raise ValueError("Wrong checkpoint")
        event("EVALUATED",name=name,success=stats["success"])
        report(root)

    os.environ["KINCHORD_PAUSE_AT"]=str(int(deadline)-900)
    event("PREFLIGHT_OK",phase=phase,deadline=deadline)
    if phase=="check":
        return
    if phase=="night":
        evaluate("no_prefix",joint,"no_prefix")
        control = train("control7",8801,"seven")
        if control is None:
            return
        evaluate("control7_val",control)
        for mode in ("no_direct","no_physics","no_jacobian","swap_history","no_motion"):
            evaluate(mode,joint,mode)
        # Both models and the 7D control are fixed before opening the test split.
        for name,model in [("test_base",base),("test_joint",joint),("test_control",control)]:
            evaluate(name,model,split="test")
        for seed in (8802,8803):
            for tag,model in [("base",base),("joint",joint)]:
                evaluate(f"roll_{tag}_{seed}",model,seed=seed)
    # The first replica shares the full training schedule, even if paused at handover.
    for seed in (8802,8803):
        for variant in ("joint","base"):
            name=f"{variant}_{seed}"
            model=train(name,seed,variant)
            if model is None:
                return
            evaluate(name+"_val",model,seed=8801)
    event("DONE")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--until",required=True)
    p.add_argument("--phase",choices=("check","night","replicas"),default="night")
    a=p.parse_args()
    deadline=datetime.fromisoformat(a.until)
    if deadline.tzinfo is None or deadline.timestamp()<=time.time():
        p.error("Specify a future timestamp with UTC offset")
    os.umask(0o077)
    with (a.root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        queue(a.root.resolve(),deadline.timestamp(),a.phase)
