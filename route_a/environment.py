"""Alicia-M v1.2 MuJoCo pick-and-place environment and Jacobian IK expert (MuJoCo 2.3.7 & 3.x)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .assets import ROOT, XML

DEFAULT_BASE_XML = ROOT / XML
TASK_PROMPT = "Pick up the red cube and place it in the green target zone."
TARGET_XY = (0.28, 0.14)
CUBE_HALF = 0.02
SPAWN_X_RANGE = (0.24, 0.34)
SPAWN_Y_RANGE = (-0.12, 0.02)
READY_JOINTS = np.array([0.0, -0.85, -1.65, 0.0, -0.75, 0.0], dtype=np.float64)


# 构造兼容 MuJoCo 2.3.7 与 3.x 的 Alicia-M v1.2 桌面抓放场景 XML（不修改原厂模型文件）。
def build_pick_place_xml(base_xml: Path = DEFAULT_BASE_XML) -> str:
    tree = ET.parse(base_xml)
    root = tree.getroot()

    compiler = root.find("compiler")
    assert compiler is not None
    if compiler.attrib.get("meshdir"):
        mesh_abs = (base_xml.parent / compiler.attrib["meshdir"]).resolve()
        compiler.attrib["meshdir"] = str(mesh_abs) + "/"
    compiler.attrib["autolimits"] = "true"

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["integrator"] = "implicit"
    option.attrib["timestep"] = "0.002"
    option.attrib["cone"] = "elliptic"
    option.attrib["noslip_iterations"] = "3"

    for mesh in root.findall(".//mesh"):
        mesh.attrib.pop("content_type", None)

    for body in root.findall(".//body"):
        if body.attrib.get("name", "").startswith(("link", "tool")):
            body.attrib["gravcomp"] = "1"

    for jnt in root.findall(".//joint"):
        jnt.attrib.pop("actuatorfrcrange", None)
        name = jnt.attrib.get("name", "")
        if name in ("joint1", "joint2", "joint3"):
            jnt.attrib["damping"] = "3.0"
        elif name in ("joint4", "joint5", "joint6"):
            jnt.attrib["damping"] = "1.2"
        elif name in ("left_finger", "right_finger"):
            jnt.attrib["damping"] = "2.5"

    # 提高双指碰撞摩擦并抑制过度穿透，使 4 cm 物块抓取稳定。
    for body_name in ("link7", "link8"):
        body = root.find(f".//body[@name='{body_name}']")
        if body is not None:
            for geom in body.findall("geom"):
                if geom.attrib.get("contype") != "0":
                    geom.attrib["condim"] = "4"
                    geom.attrib["friction"] = "2.5 0.05 0.01"
                    geom.attrib["solref"] = "0.005 1"
                    geom.attrib["solimp"] = "0.95 0.99 0.001"

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # 隐藏调试用 tool0_site 球体，避免干扰视觉输入。
    for site in root.findall(".//site"):
        if site.attrib.get("name") == "tool0_site":
            site.attrib["rgba"] = "0 0 0 0"

    # 桌面底面增强摩擦并改用柔和哑光浅灰，避免反光过曝。
    floor = worldbody.find("geom[@name='floor']")
    if floor is not None:
        floor.attrib.pop("material", None)
        floor.attrib["rgba"] = "0.78 0.80 0.82 1"
        floor.attrib["condim"] = "4"
        floor.attrib["friction"] = "1.2 0.02 0.005"

    # 绿色目标放置区（仅视觉，无碰撞）。
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "green_target_mat",
            "type": "box",
            "pos": f"{TARGET_XY[0]} {TARGET_XY[1]} 0.001",
            "size": "0.055 0.055 0.001",
            "rgba": "0.14 0.78 0.28 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # 固定外部第三人称相机（base_0_rgb），完整覆盖机械臂、红块与绿色目标区。
    # 通过目标点反推正交基，使画面居中稳定。
    cam_pos = np.array([0.66, -0.34, 0.48], dtype=np.float64)
    cam_target = np.array([0.26, 0.02, 0.08], dtype=np.float64)
    z_axis = cam_pos - cam_target
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    xyaxes_str = " ".join(f"{v:.5f}" for v in [*x_axis, *y_axis])
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "overview",
            "pos": " ".join(f"{v:.4f}" for v in cam_pos),
            "xyaxes": xyaxes_str,
            "fovy": "48",
        },
    )

    # 红色待抓取物块（4 cm 立方体，适配 Gloria-M 100 mm 行程）。
    cube_body = ET.SubElement(worldbody, "body", {"name": "target_cube", "pos": f"0.29 -0.05 {CUBE_HALF}"})
    ET.SubElement(cube_body, "freejoint", {"name": "target_cube_free"})
    ET.SubElement(
        cube_body,
        "geom",
        {
            "name": "target_cube_geom",
            "type": "box",
            "size": f"{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}",
            "rgba": "0.86 0.16 0.14 1",
            "mass": "0.04",
            "condim": "4",
            "friction": "2.2 0.05 0.01",
            "solref": "0.005 1",
            "solimp": "0.95 0.99 0.001",
        },
    )

    # 腕部 D405 相机（挂载在 link6 腕部侧支架，微向内倾角对准指尖中心与桌面物块）。
    link6 = root.find(".//body[@name='link6']")
    if link6 is not None:
        w_pos = np.array([0.075, 0.0, 0.035], dtype=np.float64)
        w_target = np.array([0.0, 0.0, 0.145], dtype=np.float64)
        w_z = w_pos - w_target
        w_z /= np.linalg.norm(w_z)
        w_up = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        w_x = np.cross(w_up, w_z)
        w_x /= np.linalg.norm(w_x)
        w_y = np.cross(w_z, w_x)
        w_xyaxes = " ".join(f"{v:.5f}" for v in [*w_x, *w_y])
        ET.SubElement(
            link6,
            "camera",
            {
                "name": "wrist_d405",
                "pos": " ".join(f"{v:.4f}" for v in w_pos),
                "xyaxes": w_xyaxes,
                "fovy": "68",
            },
        )

    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for b1, b2 in (
        ("base_link", "link1"),
        ("base_link", "link2"),
        ("link1", "link2"),
        ("link2", "link3"),
        ("link3", "link4"),
        ("link4", "link5"),
        ("link5", "link6"),
        ("link6", "link7"),
        ("link6", "link8"),
        ("link7", "link8"),
        ("link5", "link7"),
        ("link5", "link8"),
    ):
        ET.SubElement(contact, "exclude", {"body1": b1, "body2": b2})

    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    for name, joint, crange, kp, frange in (
        ("act_joint1", "joint1", "-2.7475 2.7475", "180", "-28 28"),
        ("act_joint2", "joint2", "-3.14 0.0", "240", "-28 28"),
        ("act_joint3", "joint3", "-3.14 0.0", "240", "-28 28"),
        ("act_joint4", "joint4", "-2.79 2.79", "100", "-10 10"),
        ("act_joint5", "joint5", "-1.57 1.57", "100", "-10 10"),
        ("act_joint6", "joint6", "-2.791 2.791", "80", "-10 10"),
        ("act_left_finger", "left_finger", "-0.05 0.0", "260", "-18 18"),
        ("act_right_finger", "right_finger", "0.0 0.05", "260", "-18 18"),
    ):
        ET.SubElement(
            actuator,
            "position",
            {"name": name, "joint": joint, "ctrlrange": crange, "kp": kp, "forcerange": frange},
        )

    return ET.tostring(root, encoding="unicode")


# 将云擎 7 维物理指令 [6 关节 rad, 夹爪 0..1000] 映射为 MuJoCo 8 维位置控制量。
def action7_to_ctrl8(model: mujoco.MjModel, action7: np.ndarray) -> np.ndarray:
    a = np.asarray(action7, dtype=np.float64).reshape(7)
    # 实测几何：left_finger=0, right_finger=0 为 100 mm 全开；-0.05 / +0.05 为闭合。
    close_frac = 1.0 - float(np.clip(a[6] / 1000.0, 0.0, 1.0))
    half_close = 0.05 * close_frac
    raw = np.array([*a[:6], -half_close, half_close], dtype=np.float64)
    return np.clip(raw, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])


# 从 MuJoCo 当前 qpos 读取云擎 7 维状态 [6 关节 rad, 夹爪 0..1000]。
def qpos_to_state7(data: mujoco.MjData) -> np.ndarray:
    lf, rf = float(data.qpos[6]), float(data.qpos[7])
    close_frac = float(np.clip((-lf + rf) / 0.10, 0.0, 1.0))
    gripper = (1.0 - close_frac) * 1000.0
    return np.array([*data.qpos[:6], gripper], dtype=np.float64)


# 使用 MuJoCo 解析雅可比做阻尼最小二乘逆运动学，使 tool0_site 垂直朝下对准目标点。
def solve_topdown_ik(
    model: mujoco.MjModel,
    target_xyz: np.ndarray,
    *,
    seed_q6: np.ndarray | None = None,
    max_iters: int = 120,
    damping: float = 0.04,
) -> tuple[np.ndarray, float, float]:
    ik_data = mujoco.MjData(model)
    q_lo = model.jnt_range[:6, 0].copy()
    q_hi = model.jnt_range[:6, 1].copy()
    q = np.clip(READY_JOINTS.copy() if seed_q6 is None else np.asarray(seed_q6, dtype=np.float64).copy(), q_lo, q_hi)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool0_site")
    target_xyz = np.asarray(target_xyz, dtype=np.float64)
    # 期望末端 Z 轴垂直向下 (0, 0, -1)，夹爪开合方向（Y 轴）朝向世界 Y 轴。
    desired_z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    desired_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    pos_err = 1e9
    ori_err = 1e9

    for _ in range(max_iters):
        ik_data.qpos[:6] = q
        ik_data.qpos[6:8] = 0.0
        mujoco.mj_forward(model, ik_data)
        cur_p = ik_data.site_xpos[site_id]
        cur_R = ik_data.site_xmat[site_id].reshape(3, 3)
        cur_z = cur_R[:, 2]
        cur_y = cur_R[:, 1]

        ep = target_xyz - cur_p
        # 用叉乘构造姿态误差向量，同时对齐末端朝下（主权）与偏航角（次权）。
        er = 0.65 * np.cross(cur_z, desired_z) + 0.15 * np.cross(cur_y, desired_y)
        pos_err = float(np.linalg.norm(ep))
        ori_err = float(np.linalg.norm(np.cross(cur_z, desired_z)))
        if pos_err < 1e-3 and ori_err < 1.5e-2:
            break

        mujoco.mj_jacSite(model, ik_data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, :6], jacr[:, :6]])
        err = np.concatenate([ep, er])
        JJt = J @ J.T + (damping ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.25:
            dq *= 0.25 / step_norm
        q = np.clip(q + dq, q_lo, q_hi)

    return q, pos_err, ori_err


class AliciaMPickPlaceEnv:
    """20 Hz Alicia-M v1.2 MuJoCo pick-and-place environment with overview + wrist D405 cameras."""

    # 初始化 MuJoCo 模型、渲染器与 20 Hz 控制步参数。
    def __init__(
        self,
        base_xml: Path = DEFAULT_BASE_XML,
        *,
        image_hw: tuple[int, int] = (240, 320),
        control_hz: int = 20,
        render: bool = True,
    ):
        self.base_xml = Path(base_xml)
        self.xml_str = self.scene_xml(self.base_xml)
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)
        self.image_hw = image_hw
        self.control_hz = int(control_hz)
        self.substeps = max(1, int(round((1.0 / self.control_hz) / float(self.model.opt.timestep))))
        self.renderer = mujoco.Renderer(self.model, height=image_hw[0], width=image_hw[1]) if render else None
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool0_site")
        # 求解标准起手待命位姿（位于桌面正上方、夹爪张开）。
        self.fingers = {self.model.body(name).id for name in ("link7", "link8")}
        self.home_q6, _, _ = solve_topdown_ik(self.model, np.array([0.27, -0.02, 0.17]))
        self.max_cube_z = 0.0
        self.spawn_xy = (0.29, -0.05)

    scene_xml = staticmethod(build_pick_place_xml)

    # 按随机种子重置红块位置并将机械臂置于标准上方起手位。
    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        cx = float(rng.uniform(*SPAWN_X_RANGE))
        cy = float(rng.uniform(*SPAWN_Y_RANGE))
        return self.reset_at(cx, cy, CUBE_HALF)

    # 保持两种任务的初始控制、物理稳定步数和评价状态一致。
    def reset_at(self, cx, cy, height):
        self.spawn_xy = (cx, cy)
        mujoco.mj_resetData(self.model, self.data)
        init_ctrl = action7_to_ctrl8(self.model, np.array([*self.home_q6, 980.0]))
        self.data.qpos[:8] = init_ctrl
        self.data.ctrl[:] = init_ctrl
        # 自由物体 qpos 位于索引 8..14（xyz + quat）。
        self.data.qpos[8:11] = [cx, cy, height]
        self.data.qpos[11:15] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        self.max_cube_z = float(self.cube_xyz()[2])
        self.stable_steps = 0
        self.grasp_lift = False
        self.opened, self.detached, self.speed = True, True, 0.0
        return self.observe()

    # 读取当前红色方块世界坐标。
    def cube_xyz(self) -> np.ndarray:
        return self.data.xpos[self.cube_body_id].copy()

    # 读取双视角 RGB 图像与 7 维物理状态。
    def observe(self) -> dict:
        if self.renderer is None:
            return dict(state=qpos_to_state7(self.data), cube_xyz=self.cube_xyz(),
                        tool0_xyz=self.data.site_xpos[self.site_id].copy())
        self.renderer.update_scene(self.data, camera="overview")
        overview = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="wrist_d405")
        wrist = self.renderer.render().copy()
        return {
            "overview": overview,
            "wrist_d405": wrist,
            "state": qpos_to_state7(self.data),
            "cube_xyz": self.cube_xyz(),
            "tool0_xyz": self.data.site_xpos[self.site_id].copy(),
        }

    # 执行一个 20 Hz 控制步（25 次 2 ms 物理步）并更新抬起高度记录。
    def step(self, action7: np.ndarray, *, on_substep=None) -> dict:
        ctrl = action7_to_ctrl8(self.model, action7)
        self.data.ctrl[:] = ctrl
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(self.data)
            cz = float(self.data.xpos[self.cube_body_id][2])
            if cz > self.max_cube_z:
                self.max_cube_z = cz
        # 每个控制步仅更新一次。读 evaluate 多次不会增加稳定计数。
        bodies = self.model.geom_bodyid
        contacts = set()
        for contact in self.data.contact:
            a, b = int(bodies[contact.geom1]), int(bodies[contact.geom2])
            if self.cube_body_id in (a, b):
                contacts.add(b if a == self.cube_body_id else a)
        cube = self.cube_xyz()
        self.grasp_lift |= bool(cube[2] >= 0.075 and contacts & self.fingers)
        self.detached = not bool(contacts & self.fingers)
        self.opened = bool(qpos_to_state7(self.data)[6] > 650.0)
        self.speed = float(np.linalg.norm(self.data.qvel[8:11]))
        steady = (self.grasp_lift and self.detached and self.opened and self.speed < 0.02
                  and 0 in contacts and self._placed(cube))
        self.stable_steps = self.stable_steps + 1 if steady else 0
        return self.observe()

    # 落区判定供逐步稳定性检查和最终回执共用。
    def _placed(self, cube):
        return bool(math.hypot(cube[0] - TARGET_XY[0], cube[1] - TARGET_XY[1]) <= 0.055 and cube[2] <= 0.045)

    # 按严格物理判据计算当前回合是否完成抬起并放入绿色目标区。
    def evaluate(self) -> dict:
        cube = self.cube_xyz()
        dist_xy = float(math.hypot(cube[0] - TARGET_XY[0], cube[1] - TARGET_XY[1]))
        lifted = self.grasp_lift
        placed = self._placed(cube)
        return {
            "spawn_xy": [round(self.spawn_xy[0], 4), round(self.spawn_xy[1], 4)],
            "final_cube_xyz": [round(float(x), 4) for x in cube],
            "max_cube_z_m": round(self.max_cube_z, 4),
            "target_xy_dist_m": round(dist_xy, 4),
            "lifted": lifted,
            "placed": placed,
            "success": self.stable_steps >= 6,
            "stable_steps": self.stable_steps,
            "opened": self.opened,
            "detached": self.detached,
            "speed_m_s": self.speed,
        }

    # 释放渲染器资源（兼容 MuJoCo 2.3.7 与 3.x）。
    def close(self) -> None:
        if self.renderer is not None and hasattr(self.renderer, "close"):
            self.renderer.close()


# 为当前方块初始位置生成平滑 20 Hz 抓放专家动作序列（7 维关节+夹爪）。
def plan_expert_trajectory(env: AliciaMPickPlaceEnv) -> list[np.ndarray]:
    cx, cy = env.spawn_xy
    tx, ty = TARGET_XY
    q_home = env.home_q6.copy()
    q_above_pick, _, _ = solve_topdown_ik(env.model, np.array([cx, cy, 0.14]), seed_q6=q_home)
    q_pick, _, _ = solve_topdown_ik(env.model, np.array([cx, cy, 0.024]), seed_q6=q_above_pick)
    q_lift, _, _ = solve_topdown_ik(env.model, np.array([cx, cy, 0.15]), seed_q6=q_pick)
    q_above_place, _, _ = solve_topdown_ik(env.model, np.array([tx, ty, 0.15]), seed_q6=q_lift)
    q_place, _, _ = solve_topdown_ik(env.model, np.array([tx, ty, 0.032]), seed_q6=q_above_place)
    q_retreat, _, _ = solve_topdown_ik(env.model, np.array([tx, ty, 0.14]), seed_q6=q_place)

    open_g = 980.0
    close_g = 120.0
    segments: list[tuple[np.ndarray, float, np.ndarray, float, int]] = [
        (q_home, open_g, q_above_pick, open_g, 14),
        (q_above_pick, open_g, q_pick, open_g, 14),
        (q_pick, open_g, q_pick, close_g, 10),
        (q_pick, close_g, q_pick, close_g, 6),
        (q_pick, close_g, q_lift, close_g, 14),
        (q_lift, close_g, q_above_place, close_g, 16),
        (q_above_place, close_g, q_place, close_g, 14),
        (q_place, close_g, q_place, open_g, 8),
        (q_place, open_g, q_retreat, open_g, 12),
    ]
    actions: list[np.ndarray] = []
    for q0, g0, q1, g1, n in segments:
        for i in range(1, n + 1):
            # 采用余弦平滑插值，避免起止加加速度突变。
            alpha = 0.5 - 0.5 * math.cos(math.pi * i / n)
            q = (1.0 - alpha) * q0 + alpha * q1
            g = (1.0 - alpha) * g0 + alpha * g1
            actions.append(np.array([*q, g], dtype=np.float64))
    return actions


# 入口：批量验证 IK 专家在随机场景中的物理抓放成功率并保存关键帧预览图。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-xml", type=Path, default=DEFAULT_BASE_XML)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--preview-out", type=Path, default=None)
    args = parser.parse_args()

    env = AliciaMPickPlaceEnv(args.base_xml)
    results = []
    strip_frames: list[tuple[str, np.ndarray, np.ndarray]] = []
    try:
        for idx in range(args.episodes):
            seed = args.seed_start + idx
            obs = env.reset(seed)
            plan = plan_expert_trajectory(env)
            for step_i, act in enumerate(plan):
                obs = env.step(act)
                if idx == 0 and step_i in (0, 27, 43, 57, 87, len(plan) - 1):
                    strip_frames.append((f"step {step_i}", obs["overview"], obs["wrist_d405"]))
            ev = env.evaluate()
            ev["seed"] = seed
            ev["steps"] = len(plan)
            results.append(ev)
    finally:
        env.close()

    if args.preview_out and strip_frames:
        args.preview_out.parent.mkdir(parents=True, exist_ok=True)
        w, h = 320, 240
        canvas = Image.new("RGB", (w * len(strip_frames), (h + 24) * 2), "#f4f7fb")
        draw = ImageDraw.Draw(canvas)
        for col, (lbl, ov, wr) in enumerate(strip_frames):
            draw.text((col * w + 8, 4), f"{lbl} overview", fill="#152c48")
            draw.text((col * w + 8, h + 28), f"{lbl} wrist", fill="#152c48")
            canvas.paste(Image.fromarray(ov), (col * w, 24))
            canvas.paste(Image.fromarray(wr), (col * w, h + 48))
        canvas.save(args.preview_out)

    summary = {
        "episodes": len(results),
        "lifted_count": sum(1 for r in results if r["lifted"]),
        "success_count": sum(1 for r in results if r["success"]),
        "success_rate": round(sum(1 for r in results if r["success"]) / max(len(results), 1), 4),
        "results": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["success_count"] != summary["episodes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
