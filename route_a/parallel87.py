"""One independent 8.7 training/evaluation process per idle GPU on the four-card host."""
import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def log(*parts):
    print(datetime.now().astimezone().isoformat(timespec="seconds"),*parts,flush=True)


def inventory():
    fields = "index,uuid,name,memory.free,utilization.gpu"
    lines = subprocess.check_output(["nvidia-smi","--query-gpu="+fields,
                                     "--format=csv,noheader,nounits"],text=True)
    devices = {}
    for line in lines.splitlines():
        index,uuid,name,free,util = map(str.strip,line.split(","))
        if "4090" in name:
            devices[int(index)] = (uuid,int(free),int(util))
    return devices


def processes():
    lines = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                                     "--format=csv,noheader,nounits"],text=True)
    result = {}
    for line in lines.splitlines():
        uuid,pid = map(str.strip,line.split(","))
        result.setdefault(uuid,set()).add(int(pid))
    return result


def orders(plan):
    return [(m,s) for s in plan["seeds"] for m in plan["methods"]]


def worker(run,method,seed):
    import jax
    import mujoco
    from .train87 import run_seed,protocol,read
    from .eval9 import Episode
    if jax.default_backend()!="gpu" or len(jax.devices())!=1 or mujoco.__version__!="2.3.7":
        raise RuntimeError("Expected one visible GPU and replay environment")
    if read(run/"protocol.json")!=protocol():
        raise ValueError("Different protocol")
    log(method,seed,jax.devices()[0].device_kind,"checking EGL")
    check = Episode("insert")
    try:
        from .eval9 import specs
        import numpy as np
        s = specs("insert",45,0)
        q = check.env.home_q6
        check.env.configure(s)
        check.env.cues(0,s["path"])
        check.env.data.qpos[:6] = q
        mujoco.mj_forward(check.env.model,check.env.data)
        image = check.frame("overview")
        if image.shape!=(240,320,3) or np.ptp(image)<30:
            raise ValueError("EGL render check")
    finally:
        check.close()
    log("EGL passed")
    run_seed(run,seed,only=method)


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def supervise(run,indices):
    from .train87 import protocol,model,read,digest,write,report
    cfg = protocol()
    if read(Path("outputs/ready87/plan.json"))!=cfg:
        raise ValueError("Plan does not match the local preflight")
    for seed,sha in model.M1.items():
        if digest(Path("outputs/fusion86")/f"M1_{seed}/weights.npz")!=sha:
            raise ValueError(f"Wrong M1 input {seed}")
    if (run/"protocol.json").exists() and read(run/"protocol.json")!=cfg:
        raise ValueError("Changed experiment")
    write(run/"protocol.json",cfg)
    pending = deque()
    for method,seed in orders(cfg):
        folder = run/f"{method}_{seed}"
        folder.mkdir(exist_ok=True)
        if not (folder/"results.json").exists():
            pending.append((method,seed))
    devices = inventory()
    if not indices or not set(indices)<=devices.keys():
        raise ValueError("Expected explicitly selected RTX 4090 devices")
    live = {}
    next_start = 0.
    failed = []
    excluded = set()
    def interrupt(*args):
        raise InterruptedError("signal")
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        while pending or live:
            if (run/"STOP").exists():
                raise InterruptedError("STOP")
            active = processes()
            for i,(child,job) in list(live.items()):
                others = active.get(devices[i][0],set())-{child.pid}
                if others:
                    log("yielding",i,job,others)
                    stop(child)
                    excluded.add(i)
                    pending.appendleft(job)
                    del live[i]
                elif child.poll() is not None:
                    log("exit",i,job,child.returncode)
                    del live[i]
                    if child.returncode:
                        failed.append(job)
                        excluded.add(i)
            if pending and not failed and time.monotonic()>=next_start:
                now = inventory()
                for i in indices:
                    if not pending or i in live or i in excluded:
                        continue
                    uuid,free,util = now[i]
                    if uuid!=devices[i][0] or active.get(uuid) or free<26000 or util>10:
                        continue
                    available = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
                                     if x.startswith("MemAvailable:"))
                    if available < 32*1024**2:
                        log("insufficient host memory for another worker",available,"KiB")
                        break
                    job = pending.popleft()
                    method,seed = job
                    folder = run/f"{method}_{seed}"
                    cache = Path(".cache")/f"gpu{i}"
                    cache.mkdir(parents=True,exist_ok=True)
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,MUJOCO_EGL_DEVICE_ID=str(i),
                               VLA_SAVE_INTERVAL="200",VLA_SAVE_OFFSET=str((i%4)*10),
                               JAX_COMPILATION_CACHE_DIR=str((cache/"jax").resolve()),
                               CUDA_CACHE_PATH=str((cache/"cuda").resolve()))
                    with (folder/"worker.log").open("a") as out:
                        child = subprocess.Popen([sys.executable,"-Bu","-m","route_a.parallel87",
                            str(run),"--worker",method,str(seed)],env=env,stdout=out,stderr=subprocess.STDOUT)
                    live[i] = child,job
                    log("start",i,job,child.pid)
                    next_start = time.monotonic()+16
                    break
            write(run/"status.json",dict(live={i:dict(pid=c.pid,job=j) for i,(c,j) in live.items()},
                  pending=list(pending),failed=failed,excluded=sorted(excluded)))
            if not live and (failed or (pending and time.monotonic()>=next_start)):
                raise RuntimeError("Failed job or no idle cards. Inspect status and resume.")
            if live or pending:
                time.sleep(4)
        if failed:
            raise RuntimeError(failed)
        report(run)
        write(run/"status.json",dict(stage="DONE",rollouts=cfg["simulations"]))
    finally:
        for child,_ in live.values():
            stop(child)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--worker",nargs=2)
    parser.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    args = parser.parse_args()
    if args.worker:
        worker(args.run,args.worker[0],int(args.worker[1]))
    else:
        import fcntl
        args.run.mkdir(parents=True,exist_ok=True)
        with (args.run/"scheduler.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervise(args.run,args.gpus)
