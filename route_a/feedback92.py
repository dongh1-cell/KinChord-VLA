"""Alicia-M matched loads. Only the simulator sees the applied wrench."""
import numpy as np
import mujoco as mj

from .data import feedback_features
from .environment import action7_to_ctrl8, qpos_to_state7
from .eval9 import Episode, TASKS, specs
from .tasks9 import WARM, N
from .contact9 import expert as reference_ik
from .score9 import air_score, contact_score
from .build9a import ANCHORS


def scenario(task, group, branch):
    """b and b+4 share geometry, language, material, motion plan and both camera poses."""
    if task not in TASKS or group not in range(50) or branch not in range(8):
        raise ValueError((task, group, branch))
    rng = np.random.default_rng([9201, TASKS.index(task), group])
    s = specs(task, group, branch % 4)
    # Replace the old layout centre without changing any relative coordinates.
    if task in ("eight", "brake", "push"):
        old = (s["start"]+s["goal"])/2 if task=="push" else s["goal"]
        centre = rng.uniform([.276,-.042,.119],[.294,.042,.143])
        if task == "push":
            centre[2] = old[2]
        offset = centre - old
        if task == "push":
            s["start"] += offset
        s["goal"] += offset
    else:
        offset = rng.uniform([.268,-.043,.043],[.302,.043,.057]) - s["origin"]
        s["origin"] += offset
    s["path"] += offset
    load_n = (rng.uniform(.4,1.4), rng.uniform(6.5,8.5))[branch//4]
    return s, float(load_n)


class FeedbackExpert:
    """20 Hz control with a measured static wrench and online contact residual.

    No scene identifier, object position, true load, force sensor or future
    feedback is passed to the controller. The IK path supplies the nominal plan.
    """
    def __init__(self, plan, kp, damping):
        self.plan, self.kp, self.damping = plan, kp, damping
        self.residual = np.zeros(6)
        self.weight = None

    def command(self, t, q, vel, tau, jac):
        # A gravity-compensated arm in a static hold measures J_z^T * weight.
        jz = jac[2]
        if t == 0:
            self.weight = np.clip(jz @ tau / (jz @ jz + 1e-12), 0., 12.)
        hold = jz * self.weight
        interaction = tau - self.damping*vel - hold
        self.residual = .6*self.residual + .4*np.clip(interaction, -1., 1.)
        correction = .22*(self.plan[t,:6]-q) + .25*self.residual/self.kp
        u = self.plan[t+1].copy()
        u[:6] += hold/self.kp + np.clip(correction, -.005, .005)
        return u


class Simulator:
    """One reusable physics/render context per task. Replays use the same reset."""
    def __init__(self, task, render=False):
        self.task = task
        self.engine = Episode(task, render=render)
        self.env = self.engine.env
        self.m, self.d = self.env.model, self.env.data
        self.tool = self.m.site_bodyid[self.env.site_id]
        self.kp = self.m.actuator_gainprm[:6,0].copy()
        self.jac = np.zeros((3,self.m.nv))
        self.mass = np.zeros((self.m.nv,self.m.nv))
        if self.env.substeps != 25 or abs(self.m.opt.timestep-.002)>1e-10:
            raise ValueError("Expected 500 Hz / 20 Hz")
        # The old blue clock directly displayed the time index.
        clock = self.m.body("progress" if self.engine.contact else "clock").id
        self.m.geom_rgba[self.m.geom_bodyid==clock,3] = 0.

    def close(self):
        self.engine.close()

    def step(self, u, trace=True):
        ctrl = action7_to_ctrl8(self.m,u)
        if not np.array_equal(ctrl[:6],u[:6]) or not 0 <= u[6] <= 1000:
            raise ValueError("Command clipping")
        self.d.ctrl[:] = ctrl
        if not trace:
            mj.mj_step(self.m,self.d,nstep=25)
            return
        samples = np.zeros((25,15))
        for i in range(25):
            mj.mj_step(self.m,self.d)
            samples[i,:6] = self.d.qfrc_actuator[:6]
            samples[i,6:12] = self.d.qvel[:6]
            if self.engine.contact:
                samples[i,12:] = self.env.forces()
        return samples

    def start(self, s, load_n):
        initial = self.engine.start(s)
        # An uncompensated constant tool weight in world coordinates. No change
        # to geometry, RGB, arm inertia or the policy's sensor specification.
        self.d.xfrc_applied[self.tool,2] = -load_n
        hold = initial.copy()
        # Let both loads converge to the same commanded pose *before* the
        # history starts. This equilibrium controller only sees encoder error.
        for _ in range(240):
            self.step(hold,trace=False)
            hold[:6] += .20*(initial[:6]-self.d.qpos[:6])
        if np.max(np.abs(initial[:6]-self.d.qpos[:6])) > 1e-8:
            raise ValueError("Probe did not settle")
        return hold

    def run(self, group, branch, *, mode="expert", replay=None, policy=None, details=True):
        if mode not in ("expert","nominal","replay","policy","hold"):
            raise ValueError(mode)
        s, load_n = scenario(self.task,group,branch)
        hold = self.start(s,load_n)
        e,m,d = self.env,self.m,self.d
        if mode in ("nominal","expert","hold"):
            plan = reference_ik(e,s)
            plan[:,6] = hold[6]
            teacher = FeedbackExpert(plan,self.kp,m.dof_damping[:6])
        if mode=="replay" and replay.shape!=(N,7):
            raise ValueError("Expected 80 executed steps")
        states, commands, pos, tcp, tip, contact, masses, traces = [],[],[],[],[],[],[],[]
        images = {"overview":[], "wrist_d405":[]}
        for t in range(-WARM,N+1):
            e.cues(max(0,t),s["path"])
            mj.mj_forward(m,d)
            states.append(qpos_to_state7(d))
            pos.append(d.qpos.copy())
            tcp.append(d.site_xpos[e.site_id].copy())
            if self.engine.contact:
                tip.append(d.site_xpos[e.tip].copy())
            elif self.task=="push":
                contact.append(any(e.cube_body_id in pair and e.fingers.intersection(pair)
                                   for c in d.contact for pair in [set(m.geom_bodyid[[c.geom1,c.geom2]])]))
            if t==N:
                break
            if details or mode=="policy":
                mj.mj_fullM(m,self.mass,d.qM)
                masses.append(self.mass[:6,:6].copy())
            if self.engine.renderer is not None and t in ANCHORS and (details or mode=="policy"):
                for view in images:
                    images[view].append(self.engine.frame(view))
            if t<0:
                u = hold
            elif mode=="expert":
                mj.mj_jacSite(m,d,self.jac,None,e.site_id)
                u = teacher.command(t,states[-1][:6],20*(states[-1][:6]-states[-2][:6]),
                                    traces[-1][:,:6].mean(0), self.jac[:,:6])
            elif mode=="policy":
                if t in ANCHORS:
                    _,edges = feedback_features(e,states)
                    chunk = np.asarray(policy(t,s["prompt"],images["overview"][-1],images["wrist_d405"][-1],
                                              np.asarray(states),np.asarray(commands),edges,
                                              np.asarray(traces)[:,:,:6].mean(1),np.asarray(masses)))
                    if chunk.shape!=(20,7) or not np.isfinite(chunk).all():
                        raise ValueError("Invalid policy output")
                u = chunk[t%12]
            elif mode=="replay":
                u = replay[t]
            elif mode=="nominal":
                u = plan[t+1]
            else:
                u = plan[t+1] + (hold-plan[0])
            commands.append(u.copy())
            traces.append(self.step(u))
        samples = np.concatenate(traces)
        data = dict(state=np.asarray(states),sent=np.asarray(commands),tcp=np.asarray(tcp),
                    qpos=np.asarray(pos),reference=s["path"],force500=samples[:,12:],
                    velocity500=samples[:,6:12],interval_nm=samples[:,:6].reshape(-1,25,6).mean(1))
        if self.engine.contact:
            data.update(tip=np.asarray(tip), origin=s["origin"])
            scores = contact_score(s,data)
        else:
            data.update(goal=s["goal"],contact=np.asarray(contact))
            scores = air_score(self.task,branch%4,data)
        if details:
            velocity,edges = feedback_features(e,states[:-1])
            inertia = np.asarray(masses)
            acc = np.zeros_like(velocity)
            acc[2:] = 20*np.diff(velocity[1:],axis=0)
            data.update(qvel=velocity,edges=edges.astype("f"),time=np.arange(len(states))*.05,
                        dynamics=np.stack([inertia,inertia*acc[:,None,:]],axis=-1).astype("f"),
                        frames=np.array(ANCHORS),torque500=samples[:,:6].astype("f"))
            if self.engine.renderer is not None:
                data.update({view:np.stack(frames) for view,frames in images.items()})
        return data,scores
