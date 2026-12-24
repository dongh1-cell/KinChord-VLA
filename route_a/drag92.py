"""Dynamic counterfactuals: same motor commands during a measured probe, different coupling."""
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

from .build9a import ANCHORS
from .contact9 import expert as reference_ik
from .data import feedback_features
from .environment import action7_to_ctrl8, qpos_to_state7
from .feedback92 import scenario
from .score9 import air_score
from .tasks9 import Table, N, WARM

TASKS = ("eight","brake")
PRE = 33
RESOLUTION = 1e-4


class Rig(Table):
    """Two fixed, invisible MuJoCo tendons. At most one damper is engaged."""
    @staticmethod
    def scene_xml(base):
        xml = ET.fromstring(Table.scene_xml(base))
        tendons = ET.SubElement(xml,"tendon")
        for sign in (-1,1):
            cable = ET.SubElement(tendons,"fixed",damping="0")
            for joint,coef in (("joint1",.8),("joint3",sign*.6)):
                ET.SubElement(cable,"joint",joint=joint,coef=str(coef))
        return ET.tostring(xml,encoding="unicode")


def settings(task,g,b):
    if task not in TASKS or not 0<=b<12:
        raise ValueError((task,g,b))
    s,_ = scenario(task,g,b%4)
    rng = np.random.default_rng([9292,g,TASKS.index(task),b%4])
    # A low-drag reference, and two equal-strength mirror routings.
    light,high = rng.uniform(.4,1.4), rng.uniform(21.,26.)
    return s, (light if b<4 else high), (1 if b>=8 else -1)


def identify(states,tau,damping):
    """Estimate a rank-one damping matrix from the completed probe only."""
    vel = np.diff(np.asarray(states)[:,:6],axis=0)*20
    residual = tau - damping*vel
    # Project onto the dominant reaction direction of the two coupled axes.
    # The coupling sign and its strength are both unknown to the expert.
    axis = np.zeros(6)
    axis[[0,2]] = np.linalg.svd(residual[1:14][:,[0,2]],full_matrices=False)[2][0]
    v = vel@axis
    strength = np.clip(v@(residual@axis)/(v@v+1e-10),0.,32.)
    return strength*np.outer(axis,axis)


def command(plan,t,q,kp,estimated):
    u = plan[t+1].copy()
    velocity = 20*(u[:6]-plan[t,:6])
    u[:6] += estimated@velocity/kp + .18*(plan[t,:6]-q)
    return u


def score(task,b,rec):
    return air_score(task,b%4,dict(tcp=rec["tcp"][PRE-WARM:],reference=rec["reference"]))


class DragSimulator:
    def __init__(self,task,render=False):
        self.task = task
        self.env = Rig(render=False)
        self.m,self.d = self.env.model,self.env.data
        self.m.vis.quality.offsamples = 1
        self.m.geom_rgba[self.m.geom_bodyid==self.m.body("clock").id,3] = 0
        self.kp = self.m.actuator_gainprm[:6,0].copy()
        self.renderer = mj.Renderer(self.m,240,320) if render else None
        self.camera = mj.MjData(self.m) if render else None

    def close(self):
        if self.renderer is not None and hasattr(self.renderer,"close"):
            self.renderer.close()
        self.renderer = None
        self.env.close()

    def rgb(self,images,measured):
        # Both cameras are rendered at encoder resolution. Physics and scoring
        # always use the uninterrupted, unquantized simulation state.
        view = self.camera
        view.qpos[:] = self.d.qpos
        view.qpos[:6] = measured[:6]
        view.qpos[6:8] = action7_to_ctrl8(self.m,measured)[6:8]
        view.mocap_pos[:] = self.d.mocap_pos
        mj.mj_forward(self.m,view)
        for k in images:
            self.renderer.update_scene(view,camera=k)
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            images[k].append(self.renderer.render().copy())

    def run(self,g,b,*,mode="expert",replay=None,policy=None,details=True):
        if mode not in ("expert","replay","nominal","diagonal","policy"):
            raise ValueError(mode)
        s,drag,sign = settings(self.task,g,b)
        e,m,d = self.env,self.m,self.d
        e.configure(self.task,s)
        m.tendon_damping[:] = 0.
        m.tendon_damping[int(sign>0)] = drag
        mj.mj_resetData(m,d)
        plan = reference_ik(e,s)
        plan[:,6] = 850.
        zero = plan[0,:6].copy()
        d.qpos[:8] = action7_to_ctrl8(m,plan[0])
        d.qpos[8:11] = s["start"]
        d.qpos[11:15] = [1.,0.,0.,0.]
        images = {"overview":[],"wrist_d405":[]}
        states,sent,pos,tcp,masses = [],[],[],[],[]
        raw = np.empty((PRE+N,25,12))
        inertia = np.zeros((m.nv,m.nv))
        for t in range(-PRE,N+1):
            e.cues(max(t,0),s["path"])
            mj.mj_forward(m,d)
            q = qpos_to_state7(d)
            q[:6] = zero + np.rint((q[:6]-zero)/RESOLUTION)*RESOLUTION
            q[6] = np.round(q[6],4)
            states.append(q)
            pos.append(d.qpos.copy())
            tcp.append(d.site_xpos[e.site_id].copy())
            if t==N:
                break
            if details or mode=="policy":
                mj.mj_fullM(m,inertia,d.qM)
                masses.append(inertia[:6,:6].copy())
            if self.renderer is not None and t in ANCHORS and (details or mode=="policy"):
                self.rgb(images,q)
            if t<0:
                # The probe and return are identical in all three worlds.
                u = plan[0].copy()
                if -32<=t<-28:
                    u[0] += .028
            elif mode in ("expert","diagonal"):
                if t==0:
                    estimated = identify(states,raw[:PRE,:,:6].mean(1),m.dof_damping[:6])
                    if mode=="diagonal":
                        estimated = np.diag(np.diag(estimated))
                u = command(plan,t,q[:6],self.kp,estimated)
            elif mode=="policy":
                if t in ANCHORS:
                    _,edges = feedback_features(e,states)
                    chunk = np.asarray(policy(t,s["prompt"],images["overview"][-1],images["wrist_d405"][-1],
                                              np.asarray(states),np.asarray(sent),edges,
                                              raw[:t+PRE,:,:6].mean(1),np.asarray(masses)))
                    if chunk.shape!=(20,7) or not np.isfinite(chunk).all():
                        raise ValueError("Invalid policy output")
                u = chunk[t%12]
            else:
                u = plan[t+1] if mode=="nominal" else replay[t]
            d.ctrl[:] = action7_to_ctrl8(m,u)
            if not np.array_equal(d.ctrl[:6],u[:6]) or not 0<=u[6]<=1000:
                raise ValueError("Command clipping")
            sent.append(u.copy())
            for sub in range(25):
                mj.mj_step(m,d)
                raw[t+PRE,sub,:6] = d.qfrc_actuator[:6]
                raw[t+PRE,sub,6:] = d.qvel[:6]
        data = dict(state=np.asarray(states),sent=np.asarray(sent),qpos=np.asarray(pos),
                    tcp=np.asarray(tcp),reference=s["path"],interval_nm=raw[:,:,:6].mean(1),
                    velocity500=raw[:,:,6:].reshape(-1,6))
        if details:
            vel,edges = feedback_features(e,states[:-1])
            mass = np.asarray(masses)
            acc = np.zeros_like(vel)
            acc[2:] = 20*np.diff(vel[1:],axis=0)
            data.update(qvel=vel,edges=edges.astype("f"),time=np.arange(len(states))*.05,
                        dynamics=np.stack([mass,mass*acc[:,None,:]],axis=-1).astype("f"),
                        frames=np.array(ANCHORS),torque500=raw[:,:,:6].reshape(-1,6).astype("f"))
            if self.renderer is not None:
                data.update({k:np.stack(v) for k,v in images.items()})
        return data,score(self.task,b,data)
