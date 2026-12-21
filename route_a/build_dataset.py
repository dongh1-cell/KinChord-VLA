"""Phase 3. Materialize verified Alicia-M TsFile views into immutable episode shards."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .assets import ROOT, LOCK, REV
from .data import feedback_features, window
from .environment import AliciaMPickPlaceEnv, TASK_PROMPT, action7_to_ctrl8
from .moving import MovingTrayEnv

DT = 50_000_000
PRE, STEPS = 10, 108
CAMERAS = ("overview", "wrist_d405")
PURPOSE = "simulation_behavior_cloning"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(p, data):
    p.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")


def read_episode(reader, desc):
    eid = desc["episode_id"]
    seg = reader.supervision_segment(eid,"whole",PURPOSE,"action")
    require(seg["eligible"] and seg["source_group"] == desc["source_group"], f"eligibility {eid}")
    require(desc["success"] and desc["task_steps"]==STEPS, f"episode {eid}")
    times = desc["task_start_ns"] + np.arange(-PRE,STEPS+1,dtype=np.int64)*DT
    rows = {}
    for oid in seg["observation_ids"]:
        row = reader.selector.index.by_id[oid]
        t = row["host_end_ns"]
        if times[0] <= t <= times[-1]:
            key = row["stream_id"], t
            require(key not in rows and row["publication"]["publish_end_ns"]<=t, f"clock {eid} {key}")
            rows[key] = row
    spec = dict(stream_id="action",segment_id="whole",targets_ns=times[:-1].tolist(),
                minimum_ns=int(times[0]), tolerance_ns=0)
    sup = reader.read_supervision(eid,[spec],purpose=PURPOSE)["action"]
    require(all(sup["mask"]) and list(sup["ids"])==[rows["action",t]["id"] for t in times[:-1]],
            f"command alignment {eid}")
    chosen = {"state":[rows["state",t] for t in times]}
    for cam in CAMERAS:
        chosen[cam] = [rows["observation.images."+cam,t] for t in times[PRE:-1]]
    values = reader.support_values([r for group in chosen.values() for r in group])
    obs = {k:np.stack([values[r["id"]] for r in group]) for k,group in chosen.items()}
    obs["request"] = np.asarray(sup["values"],dtype=np.float64)
    obs["timestamps_ns"] = times
    obs["time"] = (times-times[PRE])/1e9
    ids = {k:[r["id"] for r in group] for k,group in chosen.items()}
    ids["action"] = list(sup["ids"])
    return obs, ids


def augment(env, seed, data):
    obs = env.reset(seed,history=PRE) if isinstance(env,MovingTrayEnv) else env.reset(seed)
    sent = []
    speed, edges = feedback_features(env, data["state"][:-1])
    v = [env.data.qvel[:6].copy()]
    deviations = []
    for i,command in enumerate(data["request"]):
        deviations.append(abs(obs["state"]-data["state"][i]))
        ctrl = action7_to_ctrl8(env.model,command)
        sent.append(np.r_[ctrl[:6],np.clip(command[6],0,1000)])
        obs = env.step(command,on_substep=lambda d: v.append(d.qvel[:6].copy()))
    deviations.append(abs(obs["state"]-data["state"][-1]))
    errors = np.asarray(deviations)
    data.update(qvel=speed,edges=np.asarray(edges),sent=np.asarray(sent),
                replay_velocity500=np.asarray(v),replay_abs_error=errors,
                time500_ns=data["timestamps_ns"][0]+np.arange(len(v))*2_000_000)
    require(np.array_equal(data["time500_ns"][::25],data["timestamps_ns"]), "500 Hz clock")
    return dict(joint_rad=float(errors[:,:6].max()),gripper_units=float(errors[:,6].max()))


def stats(states, actions):
    result = dict(action_horizon=20,action_space="delta_6joints_abs_gripper",stats={})
    for name, arr in [("state",np.concatenate(states)),("actions",np.concatenate(actions))]:
        lo,hi = np.quantile(arr,[.01,.99],axis=0)
        narrow = hi-lo<.02
        mu = arr.mean(0)
        lo[narrow],hi[narrow] = mu[narrow]-.01,mu[narrow]+.01
        result["stats"][name] = dict(count=len(arr),q01=lo.tolist(),q99=hi.tolist(),
                                   mean=mu.tolist(),std=arr.std(0).tolist())
    return result


def export(source, out, label, report, split, limit):
    from multimodal_ingest.reader import WindowReader
    from multimodal_ingest.eligibility import validate_split
    src = source/label
    rows = report["task_grid"]
    env = (MovingTrayEnv if label=="moving" else AliciaMPickPlaceEnv)(render=False)
    try:
        with WindowReader(src/"clean",report["view"]) as rd:
            check = validate_split(rd.d, split)
            require(check["split_hash"]==report["split_hash_check"],"split hash")
            for desc in rows[:limit]:
                eid = desc["episode_id"]
                folder = out/f"{label}-{int(eid):03d}"
                folder.mkdir()
                data, ids = read_episode(rd,desc)
                error = augment(env,desc["seed"],data)
                info = dict(id=folder.name,task=label,split=split[eid],seed=desc["seed"],
                            group=desc["source_group"],source_episode=eid,
                            max_state_error=error,anchors=STEPS,files={})
                save(folder/"supports.json",ids)
                for k,x in data.items():
                    require(np.isfinite(x).all(), k)
                    np.save(folder/(k+".npy"),x,allow_pickle=False)
                info["files"] = {p.name:digest(p) for p in sorted(folder.iterdir())}
                yield info,data
                if int(eid)%10==9:
                    print(label,eid,flush=True)
    finally:
        env.close()


def build(source,out,limit=None):
    require(mujoco.__version__=="2.3.7","Use the original MuJoCo 2.3.7 runtime")
    for path,h in json.loads(LOCK.read_text()).items():
        require(digest(ROOT/path)==h,path)
    require(source.resolve().is_relative_to(Path.cwd().resolve()/"datasets"), "Use VLA-local archive copies")
    require(out.resolve().is_relative_to(Path.cwd().resolve()/"datasets"), "Write under VLA datasets")
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    manifest = dict(version=1,task_prompt=TASK_PROMPT,mujoco=mujoco.__version__,assets=REV,
                    history=8,pre=PRE,steps=STEPS,horizon=20,sources={},episodes=[])
    states, actions = [], []
    owners = {}
    for label in ("static","moving"):
        receipt = source/label/"generation.json"
        report = json.loads(receipt.read_text())
        require(report["task_prompt"]==TASK_PROMPT and report["history"]==PRE and report["control_hz"]==20
                and report["episodes"]==len(report["task_grid"])==100,"schema")
        split = {e["episode_id"]:("validation" if e["source_group"]=="alicia_m_sim_g09" else "train")
                 for e in report["task_grid"]}
        manifest["sources"][label] = dict(view=report["view"],split_hash=report["split_hash_check"],
                                           receipt_sha256=digest(receipt))
        for item,data in export(source,out,label,report,split,limit):
            require(owners.setdefault(item["group"],item["split"])==item["split"],"group leak")
            manifest["episodes"].append(item)
            if item["split"]=="train":
                states.append(data["state"][PRE:-1])
                for t in range(PRE,PRE+STEPS):
                    _,a,_,mask = window(data,t)
                    actions.append(a[mask])
    norm = stats(states,actions)
    save(out/"norm_stats.json",norm)
    manifest.update(norm_sha256=digest(out/"norm_stats.json"),build_seconds=round(time.monotonic()-start,2),
                    preview=limit is not None)
    save(out/"manifest.json",manifest)
    print(len(manifest["episodes"]),manifest["build_seconds"],"seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("datasets/phase3_sources"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int)
    args = p.parse_args()
    build(args.source,args.out,args.limit)
