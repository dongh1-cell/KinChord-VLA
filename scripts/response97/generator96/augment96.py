"""Simulation-only release and recovery batches. No model or physical hardware access."""
import argparse
from collections import Counter
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from route_a import late95 as base, audit_late95 as audit
from route_a.build92 import ANCHORS, Simulator, WARM, pair_checks, scenario
from route_a.motion_data import digest, write

TASKS = ("brake", "eight", "drawer")
# A knot (t, s) means that action t-1 ends at the state corresponding to source step s.
# Only the last 8 intervals are targets for these two recovery conditions.
MAPS = {
    "pressed": ((0, 0), (63, 63), (66, 66), (72, 66), (73, 69), (75, 74), (80, 80)),
    "rim": ((0, 0), (63, 63), (66, 68), (70, 74), (72, 76), (78, 80), (80, 80)),
}
ROOT = Path("datasets/alicia_m_augment96")


def catalog(groups):
    groups = base.train_groups(groups)
    table = base.source_table(base.SOURCE)
    jobs = {}
    for task in TASKS:
        for g in groups:
            pairs = []
            for b in range(4):
                key = f"{task}_{g:02}_{b}"
                pair = []
                for k in (b, b+4):
                    name = f"{task}_{g:02}_{k}"
                    row = table[name]
                    spec, value = scenario(task, g, k)
                    observed = tuple(row[n] for n in ("id","pair","task","group","branch","split",
                                                        "prompt","load_n","accepted"))
                    audit.check(observed == (name,key,task,g,k,"train",spec["prompt"],value,True), name)
                    audit.check(digest(base.SOURCE / "episodes" / (name+".npz")) == row["sha256"], name)
                    pair.append(row)
                audit.check(pair[0]["lam"] == pair[1]["lam"], key)
                pairs.append(pair)
            jobs[task, g] = pairs
    return jobs


def read_parent(row):
    return base.read_arrays(base.SOURCE / "episodes" / (row["id"] + ".npz"), row["sha256"])


def retime(sent, mode):
    """Preserve approach, insertion, drawer translation and gripper. Only vary release."""
    u = sent[WARM:].copy()
    audit.check(u.shape == (80, 7) and np.isfinite(u).all(), "Bad source")
    t, s = zip(*MAPS[mode])
    order = np.interp(np.arange(64, 81), t, s)
    for j in range(6):
        u[63:, j] = np.interp(order, np.arange(1, 81), u[:, j])
    return u


def exit_metrics(d, mode, score):
    force = d["force500"][WARM*25:,0].reshape(80,25).mean(1)
    z = 1000 * (d["tip"][WARM:,2] - d["origin"][2])
    touching = force > .01
    # Interval 71 ends at decision 72. The last two intervals must both be clear.
    reached = ((touching[71] and z[72] < -5) if mode == "pressed"
               else (not touching[71] and -4 <= z[72] < 10))
    released = np.flatnonzero(~touching[72:])
    exit_ok = (score["success"] and reached and score["disengaged"] and z[-1] > 10
               and not touching[-2:].any() and score["endpoint_mm"] < 3)
    return dict(contact72=bool(touching[71]), force72_n=float(force[71]),
                tip72_mm=float(z[72]), tip80_mm=float(z[-1]),
                first_free_after72=int(73+released[0]) if len(released) else None,
                intended_state=bool(reached), eligible=bool(exit_ok))


def drawer_batch(root, sim, pairs):
    output = []
    for pair in pairs:
        if (root / "STOP").exists():
            raise RuntimeError("Stop requested")
        clean = [read_parent(p) for p in pair]
        block = []
        for mode in MAPS:
            group = []
            for p, d in zip(pair, clean, strict=True):
                u = retime(d["sent"], mode)
                rec, score = sim.run(p["group"],p["branch"],mode="replay",replay=u)
                np.testing.assert_array_equal(rec["sent"][WARM:],u)
                np.testing.assert_allclose(rec["state"][:WARM+64],d["state"][:WARM+64],rtol=0,atol=1e-6)
                row = {k:p[k] for k in ("task","group","branch","split","prompt","load_n","material")}
                row.update(id=mode+"_"+p["id"], source_id=p["id"], source_sha=p["sha256"],
                           pair=mode+"_"+p["pair"], quartet=p["pair"], mode=mode,
                           metrics=score, accepted=bool(score["success"]), **exit_metrics(rec,mode,score))
                group.append((row, rec))
            pair_checks(group[0][1],group[1][1])
            block.extend(group)
        keep = all(r["eligible"] for r, _ in block)
        for row, rec in block:
            row["supervised_anchors"] = [72] if keep else []
            base.store(root, row, rec)
            output.append(row)
    return output


def check_exit(root, sim, row, p, clean, mode):
    name = row["id"] + ".npz"
    audit.check(row["source_sha"] == p["sha256"] and row["source_id"] == p["id"], name)
    for k in ("group","branch","task","split","prompt","load_n","material"):
        audit.check(row[k] == p[k], name)
    d = base.read_arrays(root/"episodes"/name,row["sha256"])
    y = base.read_arrays(root/"loads"/name,row["load_sha256"])
    audit.check(str(y.pop("parent")) == row["sha256"], name)
    audit.check(all(np.isfinite(x).all() for x in (*d.values(),*y.values())), name)
    np.testing.assert_array_equal(d["frames"], ANCHORS)
    u = retime(clean["sent"], mode)
    np.testing.assert_array_equal(u[:63], clean["sent"][WARM:WARM+63])
    np.testing.assert_array_equal(u[:,6], clean["sent"][WARM:,6])
    np.testing.assert_array_equal(d["sent"][WARM:],u)
    replay, score = sim.run(p["group"],p["branch"],mode="replay",replay=u)
    labels = base.future_labels(replay,"drawer")
    for k in ("interval_nm","dynamics"):
        labels[k] = replay.pop(k).astype("f")
    for fields, ref in ((d,replay),(y,labels),(row["metrics"],score),(row,exit_metrics(replay,mode,score))):
        for k,value in ref.items():
            if value is None:
                audit.check(fields[k] is None, k)
            else:
                np.testing.assert_allclose(fields[k],value,atol=1e-7,rtol=1e-6,err_msg=name+" "+k)
    audit.check(score["success"] == row["accepted"] and row["mode"] == mode, name)
    np.testing.assert_allclose(d["torque500"].reshape(-1,25,6).mean(1),y["interval_nm"],atol=3e-6,rtol=1e-5)
    audit.check(y["contact_valid"].all() and y["contact"][WARM+71] == row["contact72"], name)
    for view in ("overview","wrist_d405"):
        a = d[view]
        audit.check(a.shape == (7,240,320,3) and a.dtype == np.uint8, view)
        audit.check(np.all(np.ptp(a.reshape(7,-1),axis=1)>0), name)
    return tuple(d[v][-1] for v in ("overview","wrist_d405"))


def window(row, t):
    allowed = [72] if row["task"] == "drawer" else [row["peak"], row["peak"]+12]
    audit.check(row["accepted"] and row["eligible"] and row["split"] == "train"
                and row["group"] in range(40) and row["supervised_anchors"] == allowed
                and t in allowed and t in ANCHORS, "Not a supervised recovery window")
    n = min(20,80-t)
    return dict(t=t, valid_steps=n, mask=[1]*n + [0]*(20-n))


def verify_block(root, task, rows, pairs):
    sim = Simulator(task, render=False)
    try:
        by_id = {r["id"]:r for r in rows}
        expected = 16 if task=="drawer" else 32
        audit.check(len(by_id)==len(rows)==expected,"Shard size")
        for pair in pairs:
            clean = [read_parent(p) for p in pair]
            for t in ([72] if task=="drawer" else base.PEAKS):
                if task!="drawer":
                    par = base.offset(sim, clean[0], pair[0], t)
                modes = list(MAPS) if task=="drawer" else ["minus","plus"]
                block = []
                images = {}
                for tag in modes:
                    for p,d in zip(pair,clean,strict=True):
                        prefix = tag if task=="drawer" else f"p{t}_{tag}"
                        r = by_id[prefix+"_"+p["id"]]
                        audit.check(r["pair"] == prefix+"_"+p["pair"], "Pair mismatch")
                        if task=="drawer":
                            views = check_exit(root,sim,r,p,d,tag)
                        else:
                            views = audit.verify(root,r,sim,p,d,par,1 if tag=="plus" else -1,t)
                        block.append(r)
                        images[tag,p["branch"]] = views
                keep = all(r["eligible"] for r in block)
                for p in pair:
                    for a,b in zip(*(images[m,p["branch"]] for m in modes), strict=True):
                        audit.check(not np.array_equal(a,b), "Identical camera frames in paired variants")
                for r in block:
                    audit.check(bool(r["supervised_anchors"]) == keep, "Partial quartet")
                    for anchor in r["supervised_anchors"]:
                        window(r,anchor)
    finally:
        sim.close()


def shard(job):
    root, task, g, pairs, cfg_hash = job
    receipt = root/"shards"/f"{task}_{g:02}.json"
    if (root/"STOP").exists():
        raise RuntimeError("Stop requested")
    if receipt.exists():
        obj = json.loads(receipt.read_bytes())
        audit.check(obj["protocol"] == cfg_hash,"Different job")
        rows = obj["rows"]
    elif task == "drawer":
        sim = Simulator(task, render=True)
        try:
            rows = drawer_batch(root,sim,pairs)
        finally:
            sim.close()
    else:
        rows = base.worker((root,base.SOURCE,task,pairs))
    verify_block(root,task,rows,pairs)
    if not receipt.exists():
        write(receipt,dict(protocol=cfg_hash,rows=rows))
    return rows


def config(groups):
    return dict(version="augment96-v1.1", groups=groups, split="train", modes=MAPS,
                parent=digest(base.SOURCE/"manifest.json"), simulation=base.protocol(),
                generator=digest(Path(__file__)), inherited={n:digest(Path("route_a")/(n+".py"))
                  for n in ("late95","audit_late95","teach93")}, hz=20, label_horizon=20)


def finish(root, cfg_hash, groups, rows):
    rows.sort(key=lambda r:r["id"])
    names = {r["id"]+".npz" for r in rows}
    audit.check(len(names)==len(rows)==80*len(groups),"Incomplete build")
    audit.check(digest(root/"protocol.json")==cfg_hash, "Changed protocol")
    for sub, field in (("episodes","sha256"),("loads","load_sha256")):
        audit.check({p.name for p in (root/sub).glob("*.npz")}==names,"Unexpected files")
        for r in rows:
            audit.check(digest(root/sub/(r["id"]+".npz")) == r[field], r["id"])
    plan = [dict(id=r["id"],source_id=r["source_id"],task=r["task"],
                 windows=[window(r,t) for t in r["supervised_anchors"]])
            for r in rows if r["supervised_anchors"]]
    totals = {}
    for task in TASKS:
        of_task = [r for r in rows if r["task"] == task]
        for label in (MAPS if task=="drawer" else base.PEAKS):
            part = [r for r in of_task if r.get("mode",r.get("peak")) == label]
            kept = [r for r in part if r["supervised_anchors"]]
            totals[f"{task}_{label}"] = dict(candidates=len(part), passed=sum(r["accepted"] for r in part),
                retained=len(kept), layouts=sorted({r["group"] for r in kept}),
                windows=sum(len(r["supervised_anchors"]) for r in kept))
    write(root/"manifest.json",dict(protocol=cfg_hash,episodes=rows))
    manifest = digest(root/"manifest.json")
    write(root/"windows.json",dict(manifest=manifest,split="train",entries=plan))
    report = dict(version="augment96-v1.1",manifest=manifest,window_index=digest(root/"windows.json"),
                  source_episodes=len({r["source_id"] for r in rows}),groups=groups,
                  generated=len(rows),retained=len(plan),windows=sum(len(p["windows"]) for p in plan),
                  rejected=[r["id"] for r in rows if not r["supervised_anchors"]],strata=totals)
    write(root/"audit.json",report)
    print("DONE",report["generated"],report["retained"],report["windows"],flush=True)


def run(groups, root, workers, build):
    groups = base.train_groups(groups)
    jobs = catalog(groups)
    counts = Counter(r["task"] for pairs in jobs.values() for pair in pairs for r in pair)
    audit.check(counts=={k:8*len(groups) for k in TASKS},"Coverage")
    print("Checked source files",dict(counts),"layouts",groups,"candidates",80*len(groups),flush=True)
    if not build:
        return
    audit.check(1<=workers<=8,"Workers out of range")
    cfg = json.loads(json.dumps(config(groups)))
    header = root/"protocol.json"
    if header.is_file():
        audit.check(json.loads(header.read_bytes())==cfg, "Use a different root")
        audit.check(not (root/"audit.json").exists(),"Completed archive, use a new root")
    else:
        root.mkdir(parents=True,exist_ok=False)
        write(header,cfg)
    for name in ("episodes","loads","shards"):
        (root/name).mkdir(exist_ok=True)
    cfg_hash = digest(header)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(shard, (root,task,g,jobs[task,g],cfg_hash))
                   for g in groups for task in ("drawer","brake","eight")]
        try:
            for f in as_completed(pending):
                result = f.result()
                rows.extend(result)
                print("Replayed", result[0]["task"],result[0]["group"],len(rows),flush=True)
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    audit.check(cfg==json.loads(json.dumps(config(groups))),"Inputs changed during run")
    finish(root,cfg_hash,groups,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true",help="Generate and replay. Default checks the sources only.")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--groups",nargs="+",type=int,default=list(range(40)))
    p.add_argument("--workers",type=int,default=3)
    run(**vars(p.parse_args()))
