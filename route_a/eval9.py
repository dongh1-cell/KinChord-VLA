"""Six tasks, identical causal observations and 12-step receding-horizon control."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import tasks9 as a, contact9 as b
from .build9a import ANCHORS, ROOT as A
from .build9b import ROOT as B
from .data import feedback_history
from .environment import action7_to_ctrl8, qpos_to_state7, solve_topdown_ik
from .motion_data import visual_delta, write
from .score9 import air_score, contact_score
from .side9a import side_camera
from .side9b import pin_camera

TASKS = a.TASKS+b.TASKS
BLOCK = 12
W = a.WARM


def specs(task,g,branch):
    return (a if task in a.TASKS else b).scenario(task,g,branch)


def trajectory_id(task,g,branch):
    return f"{task}_{g:02}_{branch}"


def scenes(partition="test"):
    groups = {"test":range(45,50),"val":range(40,45)}[partition]
    return [(task,g,k) for task in TASKS for g in groups for k in range(4)]


def stability(d):
    metrics = {}
    for k,series in [("feedback",d["state"][W+1:]),("command",d["sent"][W:])]:
        jerk = np.linalg.norm(np.diff(series[:,:6],n=3,axis=0),axis=1)/.05**3
        boundary = np.arange(3,len(series))%BLOCK<3
        metrics[k+"_boundary"] = float(np.median(jerk[boundary]))
        metrics[k+"_p95"] = float(np.percentile(jerk,95))
    vel = d["velocity500"][W*25:]
    v = sosfiltfilt(butter(4,40,fs=500,output="sos"),vel,axis=0)
    jerk = np.linalg.norm(np.diff(v,n=2,axis=0),axis=1)/.002**2
    i = np.arange(1,len(v)-1)
    metrics["jerk40_boundary"] = float(np.median(jerk[(i>75)&(i<len(v)-75)&(i%300<75)]))
    return metrics


class Episode:
    def __init__(self,task,*,render=True):
        self.task = task
        self.contact = task in b.TASKS
        self.env = b.Contact(task) if self.contact else a.Table(render=False)
        self.env.model.vis.quality.offsamples = 1
        if task=="push":
            side_camera(self.env.model)
        if task=="insert":
            pin_camera(self.env.model)
        self.renderer = mj.Renderer(self.env.model,240,320) if render else None

    def close(self):
        if self.renderer is not None and hasattr(self.renderer,"close"):
            self.renderer.close()
        self.renderer = None
        self.env.close()

    def frame(self,camera):
        self.renderer.update_scene(self.env.data,camera=camera)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        return self.renderer.render().copy()

    def start(self,s):
        e = self.env
        q,err,_ = solve_topdown_ik(e.model,s["path"][0],seed_q6=e.home_q6)
        if err>.0015:
            raise ValueError("Invalid initial IK")
        initial = np.r_[q,850. if self.task in ("eight","brake") else 120.]
        if self.contact:
            b.reset(e,s,initial)
        else:
            e.configure(self.task,s)
            e.reset_at(*s["start"])
            mj.mj_resetData(e.model,e.data)
            e.data.qpos[:8] = action7_to_ctrl8(e.model,initial)
            e.data.qpos[8:11] = s["start"]
            e.data.qpos[11:15] = [1.,0.,0.,0.]
            e.cues(0,s["path"])
            mj.mj_forward(e.model,e.data)
            for _ in range(10):
                e.step(initial)
        return initial

    def run(self,g,branch,policy,*,physical=False,visual_motion=True):
        """Callback sees only current observations, causal history, motion, text and decision time."""
        e = self.env
        m,d = e.model,e.data
        s = specs(self.task,g,branch)
        initial = self.start(s)
        states,sent,qpos,tcp,tip,contact,trace = [],[],[],[],[],[],[]
        clipped = 0
        past = None
        motion = []
        torques,masses = [],[]
        if physical:
            from .joint89 import history
            from .data import feedback_features
            mat = np.empty((m.nv,m.nv))
        for t in range(-W,a.N+1):
            e.cues(max(t,0),s["path"])
            mj.mj_forward(m,d)
            states.append(qpos_to_state7(d))
            if physical:
                mj.mj_fullM(m,mat,d.qM)
                masses.append(mat[:6,:6].copy())
            qpos.append(d.qpos.copy())
            tcp.append(d.site_xpos[e.site_id].copy())
            if self.contact:
                tip.append(d.site_xpos[e.tip].copy())
            else:
                contact.append(any(e.cube_body_id in pair and e.fingers.intersection(pair)
                                    for c in d.contact for pair in [set(m.geom_bodyid[[c.geom1,c.geom2]])]))
            if t==a.N:
                break
            if t<0:
                u = initial
            else:
                if visual_motion and self.renderer is not None and t%BLOCK==BLOCK-4:
                    past = self.frame("overview")
                if t%BLOCK==0:
                    current = wrist = None
                    x = np.zeros(4,np.float32)
                    if self.renderer is not None:
                        current,wrist = self.frame("overview"),self.frame("wrist_d405")
                        if visual_motion:
                            x = visual_delta(past,current,t>=4)
                    motion.append(x)
                    if physical:
                        _,edges = feedback_features(e,states)
                        h = history(dict(state=np.asarray(states),sent=np.asarray(sent),edges=edges),
                                    len(sent),np.asarray(torques),np.asarray(masses))
                    else:
                        h = feedback_history(e,states,sent)
                    chunk = np.asarray(policy(t,states[-1].copy(),current,wrist,h,x.copy(),s["prompt"]))
                    if chunk.shape!=(20,7) or not np.isfinite(chunk).all():
                        raise ValueError("Invalid decoded policy output")
                u = chunk[t%BLOCK]
            ctrl = action7_to_ctrl8(m,u)
            sent.append(np.r_[ctrl[:6],np.clip(u[6],0,1000)])
            clipped += int(not np.array_equal(sent[-1],u))
            samples = []
            def observe(z):
                if physical:
                    samples.append(z.qfrc_actuator[:6].copy())
                if not self.contact:
                    trace.append(np.r_[0.,0.,0.,z.qvel[:6]])
            if self.contact:
                trace.extend(b.step(e,sent[-1],on_substep=observe if physical else None))
            else:
                e.step(sent[-1],on_substep=observe)
            if physical:
                torques.append(np.mean(samples,axis=0))
        trace = np.asarray(trace)
        data = dict(state=np.asarray(states),sent=np.array(sent),qpos=np.array(qpos),tcp=np.array(tcp),
                    tip=np.array(tip),contact=np.array(contact),velocity500=trace[:,3:],force500=trace[:,:3],
                    motion=np.array(motion),reference=s["path"],goal=s["goal"])
        if physical:
            data["actuator_nm"] = np.asarray(torques)
        scores = contact_score(s,data) if self.contact else air_score(self.task,branch,data)
        scores.update(task=self.task,group=g,branch=branch,id=trajectory_id(self.task,g,branch),
                      clipped=clipped,**stability(data))
        return scores,data


def replay():
    """Local reference and stationary controls, plus parity with stored RGB and labels."""
    assert mj.__version__=="2.3.7"
    rows = []
    for task in TASKS:
        e = Episode(task,render=False)
        rgb = Episode(task)
        root = A if task in a.TASKS else B
        try:
            for _,g,k in (r for r in scenes() if r[0]==task):
                name = trajectory_id(task,g,k)
                with np.load(root/(name+".npz"),allow_pickle=False) as f:
                    expected = dict(f)
                if task in ("push","insert"):
                    with np.load(root/"side"/(name+".npz")) as f:
                        expected.update(dict(f))
                def reference(t,state,img,wrist,h,x,text):
                    if img is not None:
                        i = ANCHORS.index(t)
                        for actual,key in [(img,"overview"),(wrist,"wrist_d405")]:
                            np.testing.assert_array_equal(actual,expected[key][i])
                        np.testing.assert_allclose(x,visual_delta(expected["previous"][i],img,t>0))
                        from .data import history_at
                        for a1,b1 in zip(h,history_at(expected,t+W),strict=True):
                            np.testing.assert_allclose(a1,b1,atol=1e-6)
                    return expected["sent"][np.minimum(t+W+np.arange(20),W+79)]
                row,d = (rgb if g==45 else e).run(g,k,reference)
                for key in ("state","sent","qpos","tcp")+(("force500",) if task in b.TASKS else ()):
                    np.testing.assert_allclose(d[key],expected[key],atol=1e-8,rtol=1e-8)
                hold,_ = e.run(g,k,lambda t,state,*args:np.tile(state,(20,1)))
                rows.append(dict(reference=row,hold=hold))
        finally:
            rgb.close()
            e.close()
        print(task,sum(r["reference"]["success"] for r in rows[-20:]),
              sum(r["hold"]["success"] for r in rows[-20:]),flush=True)
    out = Path("outputs/eval9")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"replay.json",rows)
    assert len(rows)==120 and all(r["reference"]["success"] and not r["hold"]["success"] for r in rows)


if __name__=="__main__":
    replay()
