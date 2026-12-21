"""A sliding tray for the Alicia-M MuJoCo pick-and-place task (20 Hz)."""
import xml.etree.ElementTree as ET

import numpy as np

from .environment import (AliciaMPickPlaceEnv, CUBE_HALF, DEFAULT_BASE_XML, TARGET_XY,
                            build_pick_place_xml, solve_topdown_ik)

TASK_ID = "moving_tray_v1"
START, STOP = 8, 38
HEIGHT = .004
SPEEDS = (-.06, -.04, .04, .06)


# 每四个种子覆盖两种方向和两种速度，独立抽取起点。场景在训练前确定。
def scenario(seed):
    rng = np.random.default_rng(seed)
    permutation = np.random.default_rng(seed // 4 + 900000).permutation(SPEEDS)
    return float(rng.uniform(.268, .292)), float(rng.uniform(-.09, -.045)), float(permutation[seed % 4])


# 滑台独立于方块自由关节，沿 X 轴移动，滑台表面与原桌面分离。
def tray_xml(base):
    root = ET.fromstring(build_pick_place_xml(base))
    body = ET.SubElement(root.find("worldbody"), "body", name="tray", pos=".28 -.067 .0025")
    ET.SubElement(body, "joint", name="slide", type="slide", axis="1 0 0", damping="0",
                  limited="false", frictionloss="0")
    ET.SubElement(body, "geom", name="tray_top", type="box", size=".104 .067 .0015",
                  mass="8", friction="1.2 .02 .005", rgba=".42 .48 .55 1", condim="4")
    return ET.tostring(root, encoding="unicode")


class MovingTrayEnv(AliciaMPickPlaceEnv):
    scene_xml = staticmethod(tray_xml)

    # 历史步只用于真实预热。仿真评价从相同的第 0 步和相同的初始状态开始。
    def reset(self, seed, *, history=0):
        if self.control_hz != 20 or history not in (0, 10):
            raise ValueError("Expected the bounded 20 Hz grid")
        x, y, self.velocity = scenario(seed)
        self.tick = -10
        obs = self.reset_at(x, y, HEIGHT + CUBE_HALF)
        for _ in range(10 - history):
            obs = self.step(np.r_[self.home_q6, 980.])
        return obs

    # 仅驱动滑台的广义速度。方块可滑动、被抓起或掉落，接触由求解器计算。
    def step(self, action7, *, on_substep=None):
        self.data.joint("slide").qvel[0] = self.velocity if START <= self.tick < STOP else 0.
        obs = super().step(action7, on_substep=on_substep)
        self.tick += 1
        return obs


def moving_expert(env, *, blind=False, position_age_ms=0):
    x, y = env.spawn_xy
    vx = 0. if blind else env.velocity
    # 时间偏差只进入运动补偿项，前 12 步仍指向同一初始位置。
    age_s = position_age_ms / 1000.
    q = env.home_q6.copy()
    commands = []
    # 关键帧与原有 S 阶段使用相同步数。闭合期间跟随目标，离台后转向放置区。
    knots = [(0,.17,980.), (14,.14,980.), (28,.027,980.), (38,.027,120.),
             (44,.027,120.), (58,.15,120.), (74,.15,120.), (88,.032,120.),
             (96,.032,980.), (108,.14,980.)]
    for (lo,z0,g0),(hi,z1,g1) in zip(knots,knots[1:]):
        for step in range(lo+1,hi+1):
            a = .5 - .5*np.cos(np.pi*(step-lo)/(hi-lo))
            # 第一个动作块与方向无关，给 12 步重规划的策略观察运动的机会。
            lead = min(STOP-START, max(0,step+2-START))
            follow = np.clip((step-12)/10.,0.,1.)
            xy = np.array([x + vx*(lead/20. - age_s)*follow,y])
            if hi == 14:
                xy = np.array([.27,-.02])*(1-a) + xy*a
            if lo >= 58:
                beta = a if lo == 58 else 1.
                xy = xy*(1-beta) + np.array(TARGET_XY)*beta
            target = np.r_[xy, z0+(z1-z0)*a]
            q, _, _ = solve_topdown_ik(env.model,target,seed_q6=q)
            commands.append(np.r_[q,g0+(g1-g0)*a])
    return commands
