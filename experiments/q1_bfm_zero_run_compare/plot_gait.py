"""Plot the recorded step timing, speed variations, and matched gait metrics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare import report
from .gait import contiguous


NAMES = ("Current BFM-Zero", "BFM + run reference", "SMP Forward", "Retargeted reference")
COLORS = ("#536d83", "#1a8792", "#b45d22", "#826986")


def create_plot(run, info):
    tracks = info["tracks"]
    bins = info["order"]
    means = [tracks[name]["holdout"] for name in bins[:3]]
    figure = plt.figure(figsize=(13.6, 8.5), layout="constrained")
    figure.suptitle("Q1 forward gait at comparable measured speeds", fontsize=16, fontweight="semibold")
    grid = figure.add_gridspec(3, 3, height_ratios=(1.35, 1.52, 1.46))
    speed_ax = figure.add_subplot(grid[0, :])
    contact_ax = figure.add_subplot(grid[1, :], sharex=speed_ax)
    bar_axes = [figure.add_subplot(grid[2, index]) for index in range(3)]
    dt = info["dt"]
    phys = info["physics_dt"]
    start = info["warmup_s"]
    end = min(start + 2.2, info["horizon_s"])
    with np.load(run/"rollouts.npz", allow_pickle=False) as data:
        for i, row in enumerate(means):
            v = data[f"{i}_qvel"][0, :, 0]
            times = np.arange(len(v))*dt
            speed_ax.plot(times, v, color=COLORS[i], alpha=.5, lw=1, label=NAMES[i])
            speed_ax.axhline(row["along_m_s"], color=COLORS[i], linestyle=":", lw=1.4, alpha=.85)
            samples = data[f"{i}_loads_physics"][0, :, :2]
            for foot in range(2):
                spans = contiguous(samples[:, foot] >= .05)
                y = 5 - (2*i+foot)
                contact_ax.broken_barh([(a*phys,(b-a)*phys) for a,b in spans], (y-.36, .72),
                                       color=COLORS[i], alpha=.95 if foot == 0 else .48)
    speed_ax.set(title="Instantaneous speed and 2–8 s mean", ylabel="Forward speed (m/s)", xlim=(start,end))
    speed_ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    speed_ax.tick_params(labelbottom=False)
    contact_ax.set(title="Foot load above 5% of body weight", xlabel="Replay time (s)",
                   ylim=(-.65,5.65), yticks=np.arange(5,-1,-1),
                   yticklabels=[f"{name}  {side}" for name in NAMES[:3] for side in ("L", "R")])
    contact_ax.tick_params(labelsize=8)
    bars = (
        ("cadence_hz", "Landing frequency", "steps/s", 2),
        ("advance_per_step_m", "Net advance per landing", "m", 2),
        ("shoulder_rom_deg", "Shoulder pitch range", "deg", 1),
    )
    raw = tracks["raw_reference"]
    for ax, (field,title,unit,precision) in zip(bar_axes, bars, strict=True):
        nums = [row[field] for row in means] + [raw[field]]
        columns = ax.bar(range(4), nums, color=COLORS, width=.63)
        ax.bar_label(columns, fmt=f"%.{precision}f", fontsize=8, padding=2)
        ax.set(title=title, ylabel=unit, ylim=(0,max(nums)*1.22), xticks=range(4),
               xticklabels=("BFM", "BFM + ref", "SMP", "Reference"))
        ax.tick_params(labelsize=8)
    for ax in (speed_ax, contact_ax, *bar_axes):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is contact_ax else "y", alpha=.2)
    figure_path = run/"gait_comparison.png"
    figure.savefig(figure_path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    info = json.loads((run/"summary.json").read_text())
    create_plot(run, info)
    report(run, info)
    lines = [
        "## 步态时序与动作形态", "",
        "动作曲线用同一个留出 seed。柱状图用四个留出初态的平均，参考动作的频率和步长来自其原始周期。",
        "腾空按两个脚的载荷都低于体重 2%、连续至少 25 ms 计。支撑和落脚统计按 200 Hz 受力采样计算。",
        "",
        "![平均速率、足部支撑与动作幅度](gait_comparison.png)", "",
    ]
    if info["all_tracks_speed_matched"]:
        current, ref, smp = (info["tracks"][name]["holdout"] for name in info["order"][:3])
        lines += [
            f"三路平均速度差在 {info['held_out_speed_spread_m_s']:.3f} m/s 内。"
            f"参考混合把 BFM-Zero 步频从 {current['cadence_hz']:.2f} 改为 {ref['cadence_hz']:.2f} 步/s，"
            f"每步推进分别为 {current['advance_per_step_m']:.2f} 和 {ref['advance_per_step_m']:.2f} m。"
            f"SMP Forward 为 {smp['cadence_hz']:.2f} 步/s、{smp['advance_per_step_m']:.2f} m/步，"
            "同实速下的腿部节奏和摆臂幅度差异仍然明显。", "",
        ]
    if (run/"style.json").is_file():
        style = json.loads((run/"style.json").read_text())
        lines += [
            "另用原 Q1 run1_subject2 SMP prior 对每个闭环轨迹的连续 10 帧打分。"
            "同一 prior 曾用于 SMP Forward 的训练，分数作为风格诊断。", "",
            "| 方案 | SMP 风格分 | 去噪 MSE |", "| --- | ---: | ---: |",
        ]
        for name, data in style.items():
            lines.append(f"| `{name}` | {data['mean_style_score']:.3f} | {data['mean_denoising_mse']:.3f} |")
        lines += ["", "[风格评分与 prior 指纹](style.json)", ""]
    with (run/"report.md").open("a") as file:
        file.write("\n" + "\n".join(lines))
    print(run/"report.md")


if __name__ == "__main__":
    main()
