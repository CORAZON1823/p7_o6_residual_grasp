"""验证课程先验、固定动作、轨迹接口和解析梯度方向。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from residual_env import GraspEnv
from residual_runs import export_episode, run, sample
from train_residual import estimate_gradient


def main():
    env = GraspEnv()
    env.reset(np.zeros(3))
    nominal, nom = env.step(np.zeros(3))
    np.testing.assert_array_equal(nom["qpos_target"], env.reference)
    assert nominal["success"]
    seed = 20261230
    prior, trace = run(env, seed, np.zeros(3))
    sample(env, seed)
    manual, corrected = env.step([0.02, 0.015, -0.055])
    np.testing.assert_array_equal(trace["full_qpos"][0], corrected["full_qpos"][0])
    np.testing.assert_array_equal(
        trace["qpos_target"][:, 14:], corrected["qpos_target"][:, 14:]
    )
    assert not prior["success"] and manual["success"]
    with TemporaryDirectory() as tmp:
        export_episode(env, Path(tmp) / "prior", prior, trace)
    print(
        f"标准位置抬升 {100 * nominal['final_lift_m']:.2f} cm，种子 {seed} 的开环峰值 "
        f"{100 * prior['peak_lift_m']:.2f} cm，手动固定修正末段最低抬升 {100 * manual['min_hold_lift_m']:.2f} cm"
    )
    # 在解析二次函数上核对 PGPE 梯度的符号和尺度。
    directions = np.eye(3) * np.sqrt(3)
    target = np.array([0.25, -0.4, 0.1])
    rewards = np.array(
        [
            -np.square(sign * 0.2 * v - target).sum()
            for v in directions
            for sign in (1, -1)
        ]
    )
    np.testing.assert_allclose(estimate_gradient(directions, rewards, 0.2), 2 * target)
    print("物理抓取、初始状态一致性、Viser 回放加载及解析梯度检查通过。")


if __name__ == "__main__":
    main()
