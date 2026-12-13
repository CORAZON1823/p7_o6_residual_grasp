"""一次决策对应一次抓取。策略调节双手的公共 XY 落点和偏航角，MuJoCo 执行完整动作。"""

import json
import numpy as np
import mujoco as mj

from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    JOINT_NAMES,
    REPO_ROOT,
    _load_course_model,
    _model_map,
    _set_mimic_initial_state,
)
from generate_p7_o6_physics_grasp import (
    _hand_geom_ids,
    _object_hand_contact,
    LEFT_HAND_BODY,
    RIGHT_HAND_BODY,
)

PRIOR = REPO_ROOT / "data/episode_p7_o6_physics_grasp"
FPS, SUB = 30, 30
START, END = 10, 23
N = (END - START) * FPS + 1
RANGE = 0.03
RANGES = np.array([RANGE, RANGE, np.deg2rad(8.0)])
MAX_ACTION = RANGES * 1.2
GATE, HOLD = (20 - START) * FPS, (22 - START) * FPS
OUT = REPO_ROOT / "提交材料"


def transform(xy, center, residual):
    x, y, theta = residual
    c, s = np.cos(theta), np.sin(theta)
    return (xy - center) @ np.array([[c, s], [-s, c]]) + center + [x, y]


def score(trace):
    """基准高度取保持起点姿态 0.5 s 后的桌面静止高度，检查最后 0.5 s 的每一帧。"""
    obj = trace["object_pose"][:, :3]
    z0 = obj[0, 2]
    dz = obj[:, 2] - z0
    bilateral = (trace["hand_normal_force"] > 0.05).all(axis=1)
    speed = np.linalg.norm(trace["object_velocity"][:, :3], axis=1)
    tail = slice(-15, None)
    stable = (dz >= 0.10) & bilateral & (speed <= 0.05)
    success = bool(stable[tail].all())
    # 接近阶段，评估实际手掌相对物体初始位置与先验的距离偏差。
    alignment = np.exp(-trace["alignment_error_m"] / 0.018)
    grip = bilateral[GATE - 15 : GATE].mean()
    lift = np.clip(dz[HOLD:] / 0.15, 0, 1).mean()
    keep = stable[HOLD:].mean()
    reward = 3 * alignment + grip + 2 * lift + 2 * keep + 2 * success
    return dict(
        reward=float(reward),
        success=success,
        resting_height_m=float(z0),
        final_lift_m=float(dz[-1]),
        peak_lift_m=float(dz[GATE:].max()),
        min_hold_lift_m=float(dz[tail].min()),
        max_hold_speed_m_s=float(speed[tail].max()),
        hold_bilateral_fraction=float(bilateral[tail].mean()),
        prelift_bilateral_fraction=float(grip),
        lift_bilateral_fraction=float(bilateral[GATE:].mean()),
        alignment_error_m=float(trace["alignment_error_m"]),
    )


class GraspEnv:
    def __init__(self):
        m = self.model = _load_course_model(DEFAULT_MJCF.resolve(), add_grip_pads=True)
        self.meta = json.loads((PRIOR / "metadata.json").read_text())
        assert self.meta["qpos_order"] == list(JOINT_NAMES)
        assert (self.meta["fps"], self.meta["substeps_per_frame"]) == (FPS, SUB)
        physics = self.meta["physics"]
        m.opt.timestep = 1 / (FPS * SUB)
        m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.iterations = max(m.opt.iterations, 100)
        m.opt.impratio = physics["friction_to_normal_impratio"]
        m.opt.noslip_iterations = physics["noslip_iterations"]
        self.hands = [_hand_geom_ids(m, side) for side in ("left", "right")]
        for gid in self.hands[0] | self.hands[1]:
            m.geom_friction[gid, 0] = physics["finger_slide_friction"]
        self.q, self.v, self.u = _model_map(m)
        self.limits = m.jnt_range[[m.joint(n).id for n in JOINT_NAMES]]
        self.box = m.geom("course_object_geom").id
        self.palms = [m.body(n).id for n in (LEFT_HAND_BODY, RIGHT_HAND_BODY)]
        self.data = mj.MjData(m)
        self.kp = np.repeat([220.0, 14.0], [14, 12])
        self.kd = np.repeat([18.0, 0.9], [14, 12])
        cap = np.repeat([80.0, 2.5], [14, 12])
        self.lo = np.maximum(-cap, m.actuator_ctrlrange[self.u, 0])
        self.hi = np.minimum(cap, m.actuator_ctrlrange[self.u, 1])
        with np.load(PRIOR / "telemetry.npz") as ref:
            self.reference = ref["qpos_target"][START * FPS : END * FPS + 1].astype(
                float
            )
            self.nominal_xy = m.body("course_object").pos[:2].copy()
        # 以先验中接近结束时的目标掌心位置为基准。
        self.align_frame = (16 - START) * FPS
        self.data.qpos[self.q] = self.reference[self.align_frame]
        mj.mj_forward(m, self.data)
        self.nominal_palms = self.data.xpos[self.palms, :2].copy()

    def reset(self, offset):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[self.q] = self.reference[0]
        _set_mimic_initial_state(m, d)
        box = d.joint("course_object_freejoint").qpos
        box[:2] += offset[:2]
        box[3:] = [np.cos(offset[2] / 2), 0.0, 0.0, np.sin(offset[2] / 2)]
        mj.mj_forward(m, d)
        self.observation = (
            np.r_[box[:2] - self.nominal_xy, 2 * np.arctan2(box[6], box[3])] / RANGES
        )
        self.desired_palms = transform(
            self.nominal_palms, self.nominal_xy, self.observation * RANGES
        )
        return self.observation.copy()

    def targets(self, action_residual):
        """在先验关键点上做平面刚体变换 IK，保留手指先验，插值关节残差。"""
        if not np.any(action_residual):
            return self.reference
        m = self.model
        ik = mj.MjData(m)  # 独立的运动学计算，不修改物理回合状态
        knots = np.arange(0, N, 5)
        delta = np.zeros((len(knots), 14))
        jp, jr = np.zeros((2, 3, m.nv))
        cache = {}
        for k, frame in enumerate(knots):
            ref = self.reference[frame]
            a = min(frame / FPS, 1.0)
            shift = action_residual * (a * a * (3 - 2 * a))
            key = (ref[:14].tobytes(), a)
            if key not in cache:
                ik.qpos[self.q] = ref
                mj.mj_kinematics(m, ik)
                start = ik.xpos[self.palms, :2].copy()
                move = transform(start, self.nominal_xy, shift) - start
                # 将位姿增量分成 6 小步，每步重新计算双臂雅可比。
                for _ in range(6):
                    mj.mj_kinematics(m, ik)
                    mj.mj_comPos(m, ik)
                    for side, body in enumerate(self.palms):
                        ids = slice(side * 7, side * 7 + 7)
                        mj.mj_jacBody(m, ik, jp, jr, body)
                        jac = np.vstack((jp, 0.25 * jr))[:, self.v[ids]]
                        dq = jac.T @ np.linalg.solve(
                            jac @ jac.T + 1e-5 * np.eye(6),
                            np.r_[move[side], 0.0, 0.0, 0.0, 0.25 * shift[2]] / 6,
                        )
                        ik.qpos[self.q[ids]] += dq
                cache[key] = ik.qpos[self.q[:14]] - ref[:14]
            delta[k] = cache[key]
        cmd = self.reference.copy()
        for j in range(14):
            cmd[:, j] += np.interp(np.arange(N), knots, delta[:, j])
        cmd[:, :14] = np.clip(cmd[:, :14], *self.limits[:14].T)
        return cmd

    def _control(self, cmd):
        d = self.data
        tau = (
            self.kp * (cmd - d.qpos[self.q])
            - self.kd * d.qvel[self.v]
            + d.qfrc_bias[self.v]
        )
        d.ctrl[self.u] = np.clip(tau, self.lo, self.hi)
        mj.mj_step(self.model, d)

    def step(self, action_residual):
        action = np.clip(
            np.asarray(action_residual, dtype=float), -MAX_ACTION, MAX_ACTION
        )
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("action must contain finite (dx, dy, yaw) residuals")
        target = self.targets(action)
        m, d = self.model, self.data
        # 30 Hz 的参考指令插值至课程的 900 Hz 物理控制周期。
        u = np.arange(SUB) / SUB
        commands = (
            target[:-1, None, :] + u[:, None] * np.diff(target, axis=0)[:, None, :]
        ).reshape(-1, 26)
        # 前置静置期间双臂保持相同起始目标，两种方法从完全相同的物理状态出发。
        for _ in range(FPS * SUB // 2):
            self._control(self.reference[0])
        box = d.joint("course_object_freejoint")
        trace = {
            name: np.empty((N, width))
            for name, width in [
                ("qpos", 26),
                ("qvel", 26),
                ("object_pose", 7),
                ("object_velocity", 6),
                ("hand_normal_force", 2),
                ("hand_object_contacts", 2),
            ]
        }
        trace["qpos_target"] = target
        trace["full_qpos"] = np.empty((N, m.nq))
        trace["sim_time"] = np.arange(N) / FPS
        for i in range(N):
            if i:
                for cmd in commands[(i - 1) * SUB : i * SUB]:
                    self._control(cmd)
            if i == self.align_frame:
                err = d.xpos[self.palms, :2] - self.desired_palms
                trace["alignment_error_m"] = np.linalg.norm(err, axis=1).mean()
            trace["full_qpos"][i] = d.qpos
            trace["qpos"][i] = d.qpos[self.q]
            trace["qvel"][i] = d.qvel[self.v]
            trace["object_pose"][i] = box.qpos
            trace["object_velocity"][i] = box.qvel
            contact = _object_hand_contact(m, d, self.box, *self.hands)
            trace["hand_object_contacts"][i] = contact[:2]
            trace["hand_normal_force"][i] = contact[2:]
        if (
            not all(np.isfinite(v).all() for v in trace.values())
            or abs(d.time - (END - START + 0.5)) > 1e-6
        ):
            raise RuntimeError("invalid MuJoCo trajectory")
        return score(trace), trace
