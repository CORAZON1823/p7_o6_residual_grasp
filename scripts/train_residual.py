"""使用带参数探索的策略梯度 PGPE 学习三维轨迹残差。"""

import argparse
from time import monotonic
import numpy as np
from residual_env import OUT
from residual_runs import TRAIN_SEED, pool, rollout, save_json, table


def estimate_gradient(noise, rewards, sigma):
    # 同一初始姿态分别执行 +ε 和 -ε，两者的回报差为策略更新提供方向。
    paired = rewards.reshape(-1, 2)
    return ((paired[:, 0] - paired[:, 1]) @ noise) / (2 * sigma * len(noise))


def train(workers=8, updates=24, pairs=8):
    rng = np.random.default_rng(TRAIN_SEED)
    gains = np.zeros(3)
    m, v = np.zeros(3), np.zeros(3)
    history, validation, rollouts = [], [], []
    best = -np.inf
    start = monotonic()
    folder = OUT / "训练"
    with pool(workers) as workers_pool:
        for step in range(1, updates + 1):
            progress = (step - 1) / max(1, updates - 1)
            sigma = 0.36 * (1 - progress) + 0.045 * progress
            lr = 0.15 * (1 - progress) + 0.02 * progress
            eps = rng.standard_normal((pairs, 3))
            seeds = rng.integers(100_000, 10_000_000, size=pairs)
            jobs = [
                (int(seed), gains + sign * sigma * direction)
                for seed, direction in zip(seeds, eps)
                for sign in (1, -1)
            ]
            rows = workers_pool.map(rollout, jobs, chunksize=1)
            for j, (row, job) in enumerate(zip(rows, jobs)):
                rollouts.append(
                    dict(
                        update=step,
                        sign=1 if j % 2 == 0 else -1,
                        **dict(zip(("gx", "gy", "gyaw"), job[1])),
                        **row,
                    )
                )
            rewards = np.array([r["reward"] for r in rows])
            grad = estimate_gradient(eps, rewards, sigma)
            # Adam 梯度上升，优化高斯参数分布的均值。
            m = 0.8 * m + 0.2 * grad
            v = 0.95 * v + 0.05 * grad**2
            gains += lr * (m / (1 - 0.8**step)) / (np.sqrt(v / (1 - 0.95**step)) + 1e-8)
            history.append(
                dict(
                    update=step,
                    episodes=len(rollouts),
                    mean_reward=rewards.mean(),
                    std_reward=rewards.std(),
                    success_rate=np.mean([r["success"] for r in rows]),
                    sigma=sigma,
                    lr=lr,
                    gx=gains[0],
                    gy=gains[1],
                    gyaw=gains[2],
                )
            )
            print(
                f"[训练 {step:02}/{updates}]  平均回报 {rewards.mean():.3f}  "
                f"策略参数 {gains.round(3)}  耗时 {monotonic() - start:.0f}s",
                flush=True,
            )
            table(folder / "history.csv", history)
            table(folder / "episodes.csv", rollouts)
            if step % 4 == 0 or step == updates:
                # 独立的验证集选模型。32 个测试种子只在最终评估时使用。
                val = workers_pool.map(
                    rollout, [(s, gains) for s in range(501, 509)], chunksize=1
                )
                value = float(np.mean([r["reward"] for r in val]))
                validation.append(
                    dict(
                        update=step,
                        mean_reward=value,
                        successes=sum(r["success"] for r in val),
                    )
                )
                table(folder / "validation.csv", validation)
                state = dict(
                    algorithm="PGPE",
                    seed=TRAIN_SEED,
                    update=step,
                    training_episodes=len(rollouts),
                    gains=gains.tolist(),
                    validation_return=value,
                    validation_seeds=list(range(501, 509)),
                )
                save_json(folder / "last.json", state)
                if value > best:
                    best = value
                    save_json(folder / "policy.json", state)
                print(f"  验证回报 {value:.3f}，最优 {best:.3f}", flush=True)
    print("已保存策略", folder / "policy.json")
    from report_residual import plot_rewards

    plot_rewards(history, validation, OUT / "02_训练Reward曲线.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--updates", type=int, default=24)
    args = parser.parse_args()
    if args.updates < 1 or args.workers < 1:
        parser.error("updates 和 workers 必须为正数")
    train(args.workers, args.updates)
