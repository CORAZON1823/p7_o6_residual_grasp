"""根据训练日志和逐次抓取记录绘图，核对回放并汇总结果。"""

import csv
import json
import numpy as np
import imageio_ffmpeg as ff
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from residual_env import OUT, score


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def plot_rewards(history, validation, path):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = [int(r["update"]) for r in history]
    y = np.array([float(r["mean_reward"]) for r in history])
    smooth = [y[max(0, i - 3) : i + 1].mean() for i in range(len(y))]
    ax.plot(
        x,
        y,
        color="#8daabd",
        alpha=0.85,
        marker=".",
        label="Training mean (16 episodes)",
    )
    ax.plot(x, smooth, color="#12577a", lw=2.5, label="4-update moving mean")
    ax.plot(
        [int(r["update"]) for r in validation],
        [float(r["mean_reward"]) for r in validation],
        color="#ce7027",
        marker="o",
        lw=1.4,
        label="Validation (8 poses)",
    )
    ax.set(
        xlabel="Policy update",
        ylabel="Episode reward",
        title="P7 + O6   /   Residual policy gradient",
        ylim=(0, 10.5),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pairs(rows, path):
    fig, (ax, grid) = plt.subplots(
        2,
        1,
        figsize=(9, 4.5),
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained",
    )
    values = np.array(
        [[r[key + "_success"] == "True" for r in rows] for key in ("prior", "rl")]
    )
    for i, (name, count, color) in enumerate(
        zip(["Open loop", "Residual RL"], values.sum(axis=1), ["#576b85", "#007c76"])
    ):
        pct = 100 * count / len(rows)
        ax.barh(i, pct, color=color, height=0.56)
        ax.text(
            pct + 1, i, f"{pct:.2f}%  ({count}/{len(rows)})", va="center", fontsize=10
        )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Open loop", "Residual RL"],
        xlabel="Success rate (%)",
        xlim=(0, 125),
        xticks=range(0, 101, 20),
        title="Matched initial poses   /   XY +/-3 cm, yaw +/-8 degrees",
    )
    ax.invert_yaxis()
    grid.imshow(
        values,
        cmap=matplotlib.colors.ListedColormap(["#e3a054", "#007c76"]),
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )
    grid.set(
        yticks=[0, 1],
        yticklabels=["Open loop", "Residual RL"],
        xticks=range(len(rows)),
        xticklabels=range(1, len(rows) + 1),
        xlabel="Paired trial   /   teal = success, amber = failure",
    )
    grid.tick_params(axis="x", labelsize=7)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    history = read_rows(OUT / "训练/history.csv")
    validation = read_rows(OUT / "训练/validation.csv")
    rows = read_rows(OUT / "评估/同种子明细.csv")
    s = json.loads((OUT / "评估/汇总.json").read_text())
    count = s["episodes"]
    assert len(rows) == count and len(set(r["seed"] for r in rows)) == count
    for k in ("prior", "rl"):
        assert sum(r[k + "_success"] == "True" for r in rows) == s[k]
    plot_rewards(history, validation, OUT / "02_训练Reward曲线.png")
    plot_pairs(rows, OUT / "03_成功率对比.png")
    frames, duration = ff.count_frames_and_secs(str(OUT / "04_抓取对比.mp4"))
    assert frames == 195 and abs(duration - 13) < 0.05
    pair = []
    for method in ("prior", "rl"):
        ep = OUT / "episodes" / method
        trial = json.loads((ep / "metadata.json").read_text())["trial"]
        assert trial["seed"] == s["selected_seed"]
        with np.load(ep / "telemetry.npz") as t:
            verified = score(dict(t, alignment_error_m=trial["alignment_error_m"]))
            assert verified["success"] == (method == "rl")
            pair.append((trial, t["full_qpos"][0]))
    np.testing.assert_array_equal(pair[0][1], pair[1][1])
    a, b = [p[0] for p in pair]

    def mean_error(method):
        return 1000 * np.mean([float(r[f"{method}_alignment_error_m"]) for r in rows])

    gx, gy, yaw = s["policy"]["gains"]
    text = f"""P7 + O6 双臂灵巧手抗位置扰动抓取

实验结果
在相同的 {count} 组方块初始姿态下，纯先验抓取成功 {s["prior"]} 次（{s["prior"] / count:.2%}），加入残差策略后成功 {s["rl"]} 次（{s["rl"] / count:.2%}），成功率变化 {s["gain_pp"]:+.2f} 个百分点。
其中 {s["corrected"]} 组由失败变为成功，{s["regressed"]} 组由成功变为失败。
接近动作结束时，两侧掌心与各自目标位置的平均水平误差由 {mean_error("prior"):.2f} mm 变为 {mean_error("rl"):.2f} mm。

抓取方法
取课程轨迹第 10 至 23 秒的关节目标，保留手指闭合和双臂抬升动作。
每次抓取前读取方块相对标准位置的 X、Y 偏移和偏航角，分别乘以策略学到的系数 {gx:.3f}、{gy:.3f} 和 {yaw:.3f}。
两只手按同一组修正量平移和转动，逆运动学求出双臂的关节角增量，叠加到原轨迹上。

训练记录
PGPE 训练使用随机种子 {s["policy"]["seed"]}，共 {len(history)} 轮、{history[-1]["episodes"]} 次抓取。首轮平均回报 {float(history[0]["mean_reward"]):.3f}，末轮 {float(history[-1]["mean_reward"]):.3f}。
每 4 轮在同一组 8 个验证姿态上测试。第 {s["policy"]["update"]} 轮的平均验证回报最高，为 {s["policy"]["validation_return"]:.3f}，选用该轮策略进行评估。

测试条件
测试种子为 {s["test_seed_start"]} 至 {s["test_seed_start"] + count - 1}。X、Y 各在 ±3 cm 内均匀采样，偏航角在 ±8° 内均匀采样。
两组使用相同的方块质量、摩擦系数和力矩控制参数。以方块在桌面静置后的高度为起点。
最后 0.5 秒内，方块始终抬高至少 10 cm，左右手接触法向力各大于 0.05 N，且方块线速度不超过 5 cm/s，记为成功。

录像中的一次抓取
从先验失败、残差策略成功的样本里，选取先验抬升峰值最低的一组。种子为 {s["selected_seed"]}，录像长 {duration:.0f} 秒。
方块初始偏移为 X {a["x_m"] * 100:+.2f} cm、Y {a["y_m"] * 100:+.2f} cm，偏航角 {a["yaw_deg"]:+.2f}°。
左侧沿原轨迹抓取，方块最高只抬起 {a["peak_lift_m"] * 100:.2f} cm。
右侧双手沿 X、Y 分别修正 {b["dx_m"] * 100:+.2f} cm 和 {b["dy_m"] * 100:+.2f} cm，转动 {b["dyaw_deg"]:+.2f}°。最后 0.5 秒内，方块最低仍高出初始位置 {b["min_hold_lift_m"] * 100:.2f} cm。
"""
    (OUT / "01_实验说明.txt").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
