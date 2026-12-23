"""Alicia-M pilot tasks. All simulator truth stays on the recording side."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .data import feedback_features
from .environment import (AliciaMPickPlaceEnv, action7_to_ctrl8, build_pick_place_xml,
                          qpos_to_state7, solve_topdown_ik)

TASKS = ("eight", "brake", "push")
WARM = 10
N = 80


def scenario(task, group, branch):
    if task not in TASKS or group not in range(50) or branch not in range(4):
        raise ValueError((task, group, branch))
    rng = np.random.default_rng([90901, group])
    x, y, z = rng.uniform([.276, -.042, .119], [.294, .042, .143])
    sign = 1 if branch % 2 else -1
    fast = branch >= 2
    t = np.arange(N+1)
    side = "positive" if sign > 0 else "negative"
    center = np.array([x, y, z])
    if task == "push":
        reach = rng.uniform(.055, .071)
        start = np.array([x-sign*reach/2, y, .0201])
        goal = start + [sign*reach, 0, 0]
        # Approach, sustained contact, unload.
        dx = np.interp(t, [0, 14, 24, 64, 68, 80], [-.058, -.04, -.034, reach-.034, reach-.034, reach-.054])
        path = start + np.stack([sign*dx, 0*t, .0009+0*t], 1)
        prompt = f"Push the red cube along the channel in {side} X to the green square and back away."
    else:
        start = np.array([.5, .35, .0201])
        goal = center.copy()
        if task == "eight":
            duration = 64 if fast else 80
            a = np.minimum(t/duration, 1)*2*np.pi
            path = center + np.stack([.037*np.sin(a), sign*.034*np.sin(2*a), 0*t], 1)
            prompt = f"Trace a figure eight above the red marker, first toward {side} Y, in {duration/20:g} seconds."
        else:
            duration = 15 if fast else 20
            u = np.interp(t, [0, duration, 40, 40+duration, 80], [0, 1, 1, -1, -1])
            path = center + np.outer(u, [.03, sign*.038, 0])
            prompt = f"Follow the red marker toward {side} Y in {duration/20:g} seconds, hold until two seconds, reverse and stop."
    return dict(path=path, start=start, goal=goal, sign=sign, prompt=prompt,
                mass=.075 if fast else .04, friction=.38 if fast else .22,
                gap=float(rng.uniform(.003, .006)))


class Table(AliciaMPickPlaceEnv):
    @staticmethod
    def scene_xml(base):
        root = ET.fromstring(build_pick_place_xml(base))
        world = root.find("worldbody")
        for name in ("left_rail", "right_rail"):
            ET.SubElement(world, "geom", name=name, type="box", size=".13 .004 .009",
                          pos=".29 0 .009", rgba=".16 .25 .34 1")
        for name, color in (("marker", ".95 .04 .02 1"), ("clock", ".05 .3 .95 1")):
            body = ET.SubElement(world, "body", name=name, mocap="true")
            ET.SubElement(body, "geom", name=name, type="sphere", size=".012",
                          rgba=color, conaffinity="0", contype="0")
        return ET.tostring(root, encoding="unicode")

    def configure(self, task, spec):
        m = self.model
        push = task == "push"
        m.opt.noslip_iterations = 0
        m.geom("floor").friction[0] = .2
        for i, body_id in enumerate(m.geom_bodyid):
            if body_id in self.fingers:
                m.geom_friction[i,0] = .35
        for name, direction in (("left_rail", 1), ("right_rail", -1)):
            m.geom(name).pos[1] = spec["start"][1]+direction*(.024+spec["gap"]) if push else direction*.8
            m.geom(name).rgba[3] = float(push)
        target = m.geom("green_target_mat")
        target.size[:] = [.023, .021, .001]
        target.pos[:2] = spec["goal"][:2]
        target.rgba[3] = float(push)
        m.geom("marker").rgba[3] = float(not push)
        m.geom("target_cube_geom").rgba[3] = float(push)
        m.geom("target_cube_geom").friction[0] = spec["friction"]
        body = m.body("target_cube")
        body.mass[0] = spec["mass"]
        body.inertia[:] = spec["mass"]*.04**2/6
        mj.mj_setConst(m, self.data)

    def cues(self, t, path):
        self.data.mocap_pos[0] = path[t] - [0, 0, .065]
        self.data.mocap_pos[1] = [.2+.16*t/N, -.14, .013]


def record(env, task, group, branch):
    spec = scenario(task, group, branch)
    env.configure(task, spec)
    m, d = env.model, env.data
    path = spec["path"]
    q = env.home_q6
    commands = []
    for target in path:
        q, err, _ = solve_topdown_ik(m, target, seed_q6=q)
        if err > .0015:
            raise ValueError((task, group, branch, target, err))
        commands.append(np.r_[q, 120. if task == "push" else 850.])
    env.reset_at(*spec["start"])
    mj.mj_resetData(m, d)
    d.qpos[:8] = action7_to_ctrl8(m, commands[0])
    d.qpos[8:11] = spec["start"]
    d.qpos[11:15] = [1., 0., 0., 0.]
    env.cues(0, path)
    mj.mj_forward(m, d)
    for _ in range(10):
        env.step(commands[0])
    sent = np.array([commands[0]]*WARM + commands[1:])
    states, positions, tcp, contact = [], [], [], []
    for i in range(len(sent)+1):
        env.cues(max(0, i-WARM), path)
        mj.mj_forward(m, d)
        states.append(qpos_to_state7(d))
        positions.append(d.qpos.copy())
        tcp.append(d.site_xpos[env.site_id].copy())
        contact.append(any(env.cube_body_id in pair and env.fingers.intersection(pair)
                           for c in d.contact for pair in [set(m.geom_bodyid[[c.geom1,c.geom2]])]))
        if i < len(sent):
            env.step(sent[i])
    states = np.asarray(states)
    qvel, edges = feedback_features(env, states[:-1])
    return dict(state=states, sent=sent, qpos=np.array(positions), tcp=np.array(tcp),
                contact=np.array(contact), time=np.arange(len(states))*.05, qvel=qvel,
                edges=edges.astype("f"), reference=path, goal=spec["goal"])


def metrics(task, data):
    pos = data["tcp"][WARM:]
    error = np.linalg.norm(pos-data["reference"], axis=1)*1000
    cube = data["qpos"][WARM:, 8:11]
    endpoint = np.linalg.norm(cube[-1,:2]-data["goal"][:2])*1000
    return dict(rmse_mm=float(np.sqrt(np.mean(error**2))), stop_mm=float(error[[20,60]].mean()),
                goal_mm=float(endpoint) if task == "push" else None,
                lateral_mm=float(np.max(abs(cube[:,1]-cube[0,1]))*1000),
                contact_steps=int(data["contact"][WARM:].sum()))
