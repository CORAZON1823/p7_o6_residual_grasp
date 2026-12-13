"""课程场景的共用采样、并行仿真和标准 Viser episode 导出。"""

import csv
import json
import numpy as np
import multiprocessing as mp
from residual_env import GraspEnv, START, END, N, RANGES, MAX_ACTION, OUT, REPO_ROOT

TEST_SEED = 20261213
NUM_TEST = 32
TRAIN_SEED = 42
ENV = None


def save_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def init_env():
    global ENV
    ENV = GraspEnv()


def pool(workers):
    return mp.get_context("spawn").Pool(workers, initializer=init_env)


def sample(env, seed, xy_only=False):
    """固定种子产生同一姿态，拒绝初始手部与方块重叠的样本。"""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        offset = np.zeros(3)
        n = 2 if xy_only else 3
        offset[:n] = rng.uniform(-1, 1, n) * RANGES[:n]
        obs = env.reset(offset)
        if not any(env.box in c.geom for c in env.data.contact):
            return offset, obs
    raise RuntimeError("找不到无初始接触的姿态")


def run(env, seed, gains, xy_only=False):
    offset, obs = sample(env, seed, xy_only)
    # 三个系数由回合回报更新，零系数完整保留开环目标。
    action = np.clip(gains * obs * RANGES, -MAX_ACTION, MAX_ACTION)
    score, trace = env.step(action)
    row = dict(
        seed=int(seed),
        x_m=float(offset[0]),
        y_m=float(offset[1]),
        yaw_deg=float(np.rad2deg(offset[2])),
        dx_m=float(action[0]),
        dy_m=float(action[1]),
        dyaw_deg=float(np.rad2deg(action[2])),
        **score,
    )
    return row, trace


def rollout(job):
    return run(ENV, *job)[0]


def baseline(workers, folder=OUT / "评估"):
    jobs = [
        (seed, np.zeros(3), False) for seed in range(TEST_SEED, TEST_SEED + NUM_TEST)
    ]
    with pool(workers) as p:
        rows = list(p.imap(rollout, jobs))
    table(folder / "baseline.csv", rows)
    print(f"纯先验成功 {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
    return rows


def export_episode(env, path, row, trace):
    from linker_sim_viser.config import load_robot_config
    from linker_sim_viser.episode import load_episode

    path.mkdir(exist_ok=True, parents=True)
    keys = [
        "schema_version",
        "robot",
        "qpos_units",
        "qpos_order",
        "fps",
        "substeps_per_frame",
        "mujoco_timestep",
        "telemetry",
    ]
    meta = {k: env.meta[k] for k in keys}
    kfs = [
        {"time_s": k["time_s"] - START, "label": k["label"]}
        for k in env.meta["keyframes"]
        if START <= k["time_s"] <= END
    ]
    physics = dict(env.meta["physics"], robot_starts_and_ends_at_zero=False)
    meta.update(
        episode=path.name,
        source="mujoco_contact_grasp",
        frame_count=N,
        duration_s=END - START,
        physics=physics,
        keyframes=kfs,
        trial=row,
        lift=dict(
            commanded_height_m=0.15,
            measured_height_gain_m=row["peak_lift_m"],
            prelift_bilateral_contact_fraction=row["prelift_bilateral_fraction"],
            both_hands_contact_fraction=row["lift_bilateral_fraction"],
            success=row["success"],
        ),
    )
    save_json(path / "metadata.json", meta)
    arrays = {k: v for k, v in trace.items() if k != "alignment_error_m"}
    arrays["hand_object_contacts"] = arrays["hand_object_contacts"].astype(np.int32)
    np.savez_compressed(path / "telemetry.npz", **arrays)
    robot = load_robot_config(REPO_ROOT / "configs/robots/p7_i1_o6_bimanual.yaml")
    ep = load_episode(path, robot)
    assert ep.has_evidence and ep.n_frames == N and ep.qpos_raw.shape == (N, 26)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="只测纯先验开环")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    baseline(args.workers)
