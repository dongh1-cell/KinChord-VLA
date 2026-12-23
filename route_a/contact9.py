"""Alicia-M instrumented contact tasks, 20 Hz controller and 500 Hz contact samples."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .environment import (AliciaMPickPlaceEnv, action7_to_ctrl8, build_pick_place_xml,
                          qpos_to_state7, solve_topdown_ik)
from .tasks9 import N, WARM
from .data import feedback_features

TASKS = ("drawer","wipe","insert")
LENGTH = .060
RED = ".92 .06 .04 1"
BLUE = ".15 .35 .56 1"


def scenario(task, group, branch):
    if task not in TASKS or group not in range(50) or branch not in range(4):
        raise ValueError((task,group,branch))
    rng = np.random.default_rng([90902,group])
    origin = rng.uniform([.268,-.043,.043],[.302,.043,.057])
    sign = 1 if branch%2 else -1
    hard = branch>=2
    side = "positive" if sign>0 else "negative"
    travel = float(rng.uniform(.049,.065))
    clearance = .0015 if hard else .003
    if task=="drawer":
        # Enter the slot, take up backlash, translate the unactuated drawer and disengage.
        start = -sign*travel/2
        goal = -start
        times = [0,12,20,63,68,74,80]
        points = [[x,0,z] for x,z in [(start,.024),(start,-.009),(start+sign*.005,-.009),
                  (goal+sign*.005,-.009),(goal+sign*.005,-.009),(goal,-.009),(goal,.021)]]
        prompt = ("Close" if sign>0 else "Open")+" the drawer with the pin, then lift out of the red handle."
        physical = dict(damping=4. if hard else 1., friction=.35 if hard else .12,travel=travel)
    elif task=="wipe":
        times = [0,10,26,32,48,54,70,80]
        points = [[x,sign*y,z] for x,y,z in [(-.018,-.037,.018),(-.018,-.037,-.003),
                  (-.018,.037,-.003),(0,.037,-.003),(0,-.037,-.003),(.018,-.037,-.003),
                  (.018,.037,-.003),(.018,.037,.018)]]
        prompt = f"Wipe the green patch in three passes starting toward {side} Y, then lift."
        physical = dict(friction=.44 if hard else .18)
        goal = 0.
    else:
        # Pre-held pin, above-rim alignment followed by a slow descent onto the seat.
        offset = rng.uniform(.012,.021)
        times = [0,18,30,44,73 if hard else 63,80]
        points = [[sign*offset,.009,.027],[sign*.003,.002,.018],[0,0,.009],
                  [0,0,-.004],[0,0,-.0265],[0,0,-.0265]]
        prompt = ("Slowly align" if hard else "Align")+" the held pin over the green socket and insert it vertically until seated."
        physical = dict(clearance=clearance,offset=float(sign*offset))
        goal = .025
    path = np.stack([np.interp(np.arange(N+1),times,p) for p in np.transpose(points)],axis=1)
    return dict(task=task,origin=origin,sign=sign,goal=goal,physics=physical,prompt=prompt,
                path=origin+path+[0,0,LENGTH])


class Contact(AliciaMPickPlaceEnv):
    def __init__(self,task):
        self.task = task
        super().__init__(render=False)
        self.model.vis.quality.offsamples = 1
        self.tip = self.model.site("tip").id
        self.tool = self.model.geom("tool").id
        self.seat = self.model.geom("seat").id if task=="insert" else -1
        self.model.geom_solref[self.tool,0] = dict(drawer=.017,wipe=.065,insert=.033)[task]
        self.parts = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g]==self.cube_body_id}

    def scene_xml(self,base):
        root = ET.fromstring(build_pick_place_xml(base))
        world = root.find("worldbody")
        world.remove(world.find("geom[@name='green_target_mat']"))
        world.remove(world.find("body[@name='target_cube']"))
        root.find("option").set("noslip_iterations","0")
        clock = ET.SubElement(world,"body",mocap="true",name="progress")
        ET.SubElement(clock,"geom",type="sphere",size=".012",rgba=".05 .3 .95 1",contype="0",conaffinity="0")
        tool = root.find(".//body[@name='tool0']")
        ET.SubElement(tool,"site",name="tip",pos="0 0 .060",size=".001",rgba="0 0 0 0")
        ET.SubElement(tool,"geom",type="cylinder",size=".004 .021",pos="0 0 .019",
                      rgba=RED,contype="0",conaffinity="0",mass=".001")
        pad = self.task=="wipe"
        ET.SubElement(tool,"geom",name="tool",type="sphere" if pad else "cylinder",
                      size=".014" if pad else ".005 .014",pos="0 0 .046",
                      mass=".002",rgba=RED,friction=".12 .001 .0001",solref=".007 1")
        fixture = ET.SubElement(world,"body",name="target_cube",pos=".28 0 .05")
        def box(name,size,pos,color=BLUE):
            ET.SubElement(fixture,"geom",name=name,type="box",size=size,pos=pos,rgba=color,
                          friction=".18 .001 .0001",solref=".007 1",density="400")
        if self.task=="drawer":
            ET.SubElement(fixture,"joint",type="slide",axis="1 0 0",name="slide",range="-.034 .034")
            box("tray",".053 .048 .005",".039 0 -.024")
            box("front",".005 .048 .014","-.015 0 -.006",RED)
            box("back",".005 .048 .014",".015 0 -.006",RED)
            for i in (-1,1):
                box("rim"+str(i),".053 .003 .012",f".039 {i*.045} -.01")
                ET.SubElement(world,"geom",type="box",size=".105 .004 .012",name="rail"+str(i),
                              pos=f".315 {i*.055} .03",rgba=".25 .26 .28 1",contype="0",conaffinity="0")
        else:
            fixture.set("mocap","true")
            if pad:
                box("pad",".029 .043 .006","0 0 -.006",".12 .72 .39 1")
            else:
                box("seat",".034 .034 .005","0 0 -.030")
                for i in (-1,1):
                    for axis in ("x","y"):
                        box(axis+str(i),".012 .032 .0125" if axis=="x" else ".008 .012 .0125",
                            "0 0 -.0125",".12 .72 .39 1")
        return ET.tostring(root,encoding="unicode")

    def configure(self,spec):
        m = self.model
        self.origin = spec["origin"]
        p = spec["physics"]
        if self.task=="drawer":
            m.body("target_cube").pos[:] = self.origin
            m.joint("slide").range[:] = [-p["travel"]/2,p["travel"]/2]
            m.dof_damping[8] = p["damping"]
            m.dof_frictionloss[8] = p["friction"]
            for i in (-1,1):
                m.geom("rail"+str(i)).pos[:] = self.origin+[.039,i*.055,-.019]
        elif self.task=="wipe":
            m.geom("pad").friction[0] = p["friction"]
        else:
            for i in (-1,1):
                for j,axis in enumerate(("x","y")):
                    m.geom(axis+str(i)).pos[j] = i*(.017+p["clearance"])
        mj.mj_setConst(m,self.data)

    def cues(self,t,path):
        self.data.mocap_pos[0] = [.2+.16*t/N,-.14,.013]
        if self.task!="drawer":
            self.data.mocap_pos[1] = self.origin

    def forces(self):
        f = np.zeros(3)
        wrench = np.empty(6)
        for c in range(self.data.ncon):
            pair = self.data.contact[c]
            a,b = pair.geom1,pair.geom2
            if self.tool in (a,b) and (a in self.parts or b in self.parts):
                mj.mj_contactForce(self.model,self.data,c,wrench)
                f[0] += wrench[0]
                if self.seat in (a,b):
                    f[1] += wrench[0]
            elif a in self.parts or b in self.parts:
                mj.mj_contactForce(self.model,self.data,c,wrench)
                f[2] += wrench[0]
        return f


def expert(env,spec):
    q = env.home_q6
    commands = []
    for xyz in spec["path"]:
        q,err,_ = solve_topdown_ik(env.model,xyz,seed_q6=q)
        if err>.0015:
            raise ValueError((xyz,err))
        commands.append(np.r_[q,120.])
    return np.asarray(commands)


def step(env,u,*,on_substep=None):
    env.data.ctrl[:] = action7_to_ctrl8(env.model,u)
    trace = np.empty((env.substeps,9))
    for i in range(env.substeps):
        mj.mj_step(env.model,env.data)
        if on_substep is not None:
            on_substep(env.data)
        trace[i,:3] = env.forces()
        trace[i,3:] = env.data.qvel[:6]
    return trace


def reset(env,spec,initial):
    env.configure(spec)
    m,d = env.model, env.data
    mj.mj_resetData(m,d)
    d.qpos[:8] = action7_to_ctrl8(m,initial)
    if env.task=="drawer":
        d.qpos[8] = -spec["goal"]
    env.cues(0,spec["path"])
    mj.mj_forward(m,d)
    for _ in range(10):
        step(env,initial)


def record(env,spec):
    commands = expert(env,spec)
    reset(env,spec,commands[0])
    sent = np.concatenate((np.repeat(commands[:1],WARM,axis=0),commands[1:]))
    d = env.data
    states,positions,tcp,tip,trace = [],[],[],[],[]
    for i in range(len(sent)+1):
        env.cues(max(0,i-WARM),spec["path"])
        mj.mj_forward(env.model,d)
        states.append(qpos_to_state7(d))
        positions.append(d.qpos.copy())
        tcp.append(d.site_xpos[env.site_id].copy())
        tip.append(d.site_xpos[env.tip].copy())
        if i<len(sent):
            trace.extend(step(env,sent[i]))
    states = np.array(states)
    qvel,edges = feedback_features(env,states[:-1])
    tr = np.asarray(trace)
    return dict(state=states,sent=sent,qpos=np.array(positions),tcp=np.array(tcp),tip=np.array(tip),
                force500=tr[:,:3],velocity500=tr[:,3:],time=np.arange(len(states))*.05,
                qvel=qvel,edges=edges.astype("f"),reference=spec["path"],origin=spec["origin"])
