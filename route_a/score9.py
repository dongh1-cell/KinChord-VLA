"""Task scores shared by generation and closed-loop evaluation."""
import numpy as np
from .tasks9 import WARM


def contact_score(spec,d):
    task = spec["task"]
    tip = d["tip"][WARM:] - spec["origin"]
    f = d["force500"][25*WARM:]
    force = f[:,0]
    hits = force.reshape(-1,25).mean(1)>.01
    result = dict(peak_n=float(force.max()),contact_steps=int(hits.sum()),
                  other_peak_n=float(f[:,2].max()))
    if task=="drawer":
        x = d["qpos"][WARM:,8]
        err = abs(x-spec["goal"])*1000
        result.update(endpoint_mm=float(err[-1]),travel_mm=float(abs(x[-1]-x[0])*1000),
                      disengaged=bool(tip[-1,2]>.01 and not hits[-1]),
                      backlash_mm=float(np.maximum(-spec["sign"]*np.diff(x),0).sum()*1000))
        ok = err[-1]<3 and result["disengaged"] and hits.sum()>=8
    elif task=="wipe":
        # Geometric pad footprint at the end of each loaded control interval.
        grid = np.stack(np.meshgrid(np.linspace(-.029,.029,30),np.linspace(-.043,.043,44)),-1)
        points = tip[1:,:2][hits]
        covered = np.any(((grid[:,:,None]-points)**2).sum(-1)<=.014**2,axis=-1)
        scan = force[250:1750]
        result.update(coverage=float(covered.mean()),duty=float((scan>.01).mean()),
                      mean_n=float(scan.mean()),std_n=float(scan.std()),
                      turn_peak_n=float(force.reshape(80,25)[[25,26,31,32,47,48,53,54]].max()))
        ok = covered.mean()>=.9 and result["duty"]>=.65 and abs(tip[-1,2]-.018)<.01
    else:
        depth = -tip[:,2]*1000
        result.update(depth_mm=float(depth[-1]),radial_mm=float(np.linalg.norm(tip[-1,:2])*1000),
                      seat_ms=int(2*np.sum(f[:,1]>.01)),wall_peak_n=float((force-f[:,1]).max()),
                      jam=bool(depth[-1]<22 and force.max()>1))
        ok = (22<=depth[-1]<=27 and result["radial_mm"]<=spec["physics"]["clearance"]*1000+.5
              and f[-125:,1].mean()>.01)
    result["success"] = bool(ok and f[:,2].max()<1 and force.max()<30)
    return result


def air_score(task,branch,d):
    pos = d["tcp"][WARM:]
    diff = pos-d["reference"]
    err = np.linalg.norm(diff,axis=1)*1000
    out = dict(rmse_mm=float(np.sqrt(np.mean(err**2))))
    if task=="eight":
        out.update(p95_mm=float(np.percentile(err,95)),success=out["rmse_mm"]<8 and err[-1]<10)
    elif task=="brake":
        t = 15 if branch>=2 else 20
        stops = [t,40+t]
        settle, overshoot = [], []
        for i,end in zip(stops,[40,80]):
            bad = np.flatnonzero(err[i:end+1]>3)
            settle.append(0 if not bad.size else int(bad[-1]+1)*50)
            v = d["reference"][i]-d["reference"][i-t]
            overshoot.append(max(0.,float(np.max(diff[i:end+1]@v)/np.linalg.norm(v)*1000)))
        out.update(arrival_mm=float(err[stops].mean()),settle_ms=max(settle),overshoot_mm=max(overshoot))
        out["success"] = out["arrival_mm"]<8 and max(settle)<=300 and out["rmse_mm"]<10
    else:
        cube = d["qpos"][WARM:,8:11]
        out.update(goal_mm=float(np.linalg.norm(cube[-1,:2]-d["goal"][:2])*1000),
                   lateral_mm=float(abs(cube[:,1]-cube[0,1]).max()*1000),
                   contact_steps=int(d["contact"][WARM:].sum()))
        out["success"] = (out["goal_mm"]<5 and out["lateral_mm"]<5 and out["contact_steps"]>0
                          and cube[:,2].max()<.025)
    out["success"] = bool(out["success"])
    return out
