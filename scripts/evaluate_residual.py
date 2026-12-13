"""两种方法在相同物理配置、相同 32 个初始条件下评估并导出实测轨迹。"""

import argparse
import json
import numpy as np
from residual_env import OUT, GraspEnv
from residual_runs import (
    TEST_SEED,
    NUM_TEST,
    baseline,
    pool,
    rollout,
    run,
    table,
    save_json,
    export_episode,
)


def evaluate(workers):
    model = json.loads((OUT / "训练/policy.json").read_text())
    gains = np.asarray(model["gains"])
    prior = baseline(workers)
    jobs = [(i, gains) for i in range(TEST_SEED, TEST_SEED + NUM_TEST)]
    with pool(workers) as p:
        rl = list(p.imap(rollout, jobs))
    rows = []
    corrected = []
    for a, b in zip(prior, rl, strict=True):
        keys = ("seed", "x_m", "y_m", "yaw_deg", "resting_height_m")
        assert all(a[k] == b[k] for k in keys)
        rows.append(
            {
                **{k: a[k] for k in keys},
                **{
                    f"{label}_{k}": v
                    for label, d in [("prior", a), ("rl", b)]
                    for k, v in d.items()
                    if k not in keys
                },
            }
        )
        if b["success"] and not a["success"]:
            corrected.append((a, b))
    table(OUT / "评估/同种子明细.csv", rows)
    counts = [sum(r["success"] for r in group) for group in (prior, rl)]
    summary = dict(
        test_seed_start=TEST_SEED,
        episodes=NUM_TEST,
        prior=counts[0],
        rl=counts[1],
        gain_pp=100 * (counts[1] - counts[0]) / NUM_TEST,
        corrected=len(corrected),
        regressed=sum(a["success"] and not b["success"] for a, b in zip(prior, rl)),
        selected_seed=None,
        policy=model,
    )
    save_json(OUT / "评估/汇总.json", summary)
    from report_residual import plot_pairs, read_rows

    plot_pairs(read_rows(OUT / "评估/同种子明细.csv"), OUT / "03_成功率对比.png")
    print(
        f"先验 {counts[0]}/{NUM_TEST}，RL {counts[1]}/{NUM_TEST}，差值 {summary['gain_pp']:+.2f} 个百分点"
    )
    if not corrected:
        raise RuntimeError(
            "已保存全部评估记录。本次没有先验失败且 RL 成功的配对，请检查训练记录。"
        )
    # 优先展示先验抬升最小的一次，回放不影响上述统计。
    a, b = min(corrected, key=lambda pair: pair[0]["peak_lift_m"])
    env = GraspEnv()
    traces = []
    for name, expected, g in [("prior", a, np.zeros(3)), ("rl", b, gains)]:
        row, trace = run(env, a["seed"], g)
        assert row["success"] == expected["success"]
        np.testing.assert_allclose(
            row["final_lift_m"], expected["final_lift_m"], atol=1e-7
        )
        export_episode(env, OUT / "episodes" / name, row, trace)
        traces.append(trace)
    np.testing.assert_array_equal(traces[0]["full_qpos"][0], traces[1]["full_qpos"][0])
    summary["selected_seed"] = a["seed"]
    save_json(OUT / "评估/汇总.json", summary)
    print("标准回放已导出，种子", a["seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    evaluate(parser.parse_args().workers)
