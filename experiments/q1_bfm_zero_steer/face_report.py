"""Plot and document Q1 travel and facing tracking from paired rollouts."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .face_evaluate import BASELINE, MEASURES, save_rows, summarize
from .report import fmt, percent, table


DISPLAY = {
    BASELINE: "Calibrated mix / travel only",
    "joint_yaw_rate": "Joint velocity + yaw-rate latent",
    "turn_delta": "Calibrated mix + yaw latent correction",
}
PLOTS = (
    ("direction_mae_deg", "Travel direction MAE", "deg"),
    ("face_mae_deg", "Pelvis facing MAE", "deg"),
    ("speed_mae_m_s", "Speed magnitude MAE", "m/s"),
    ("velocity_rmse_m_s", "XY velocity RMSE", "m/s"),
    ("survived", "Full-episode survival", "%"),
    ("joint_tracking_fraction", "Both commands tracked", "%"),
)


def read_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in MEASURES + ("target_speed_m_s",):
            row[field] = float(row[field]) if row[field] else None
        row["survived"] = int(row["survived"])
        for field in ("target_dir_deg", "face_dir_deg", "face_minus_travel_deg", "episode", "segment"):
            row[field] = int(row[field])
    return rows


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {label: summarize(values) for label, values in groups.items()}


def axis_values(entry, metric, unit):
    val = entry[metric]
    return np.nan if val is None else val * (100 if unit == "%" else 1)


def matrix_figure(path, bearings, cells, selected, speeds):
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 13.4), layout="constrained")
    fig.suptitle(f"Q1 independent travel and pelvis-facing commands  |  {DISPLAY[selected]}",
                 fontsize=16, fontweight="semibold")
    fig.supxlabel(
        f"Command angles are offsets from reset yaw  •  {', '.join(f'{speed:g}' for speed in speeds)} m/s"
        f"  •  {next(iter(cells.values()))['episodes']} episodes per cell", fontsize=10,
    )
    for ax, (metric, title, unit) in zip(axes.flat, PLOTS):
        values = np.array([[axis_values(cells[d, f], metric, unit) for f in bearings] for d in bearings])
        cap = 100 if unit == "%" else max(np.nanmax(values), 1e-3)
        image = ax.imshow(values, vmin=0, vmax=cap, cmap="viridis" if unit == "%" else "YlOrRd", origin="lower")
        fig.colorbar(image, ax=ax, shrink=0.82, pad=0.025, label=unit)
        ax.set(title=title, xlabel="Face command (deg)", ylabel="Travel command (deg)",
               xticks=range(len(bearings)), xticklabels=bearings, yticks=range(len(bearings)), yticklabels=bearings)
        ax.tick_params(length=0, labelsize=9)
        for i, j in np.ndindex(values.shape):
            val = values[i, j]
            text_color = "white" if (val < .45 * cap if unit == "%" else val > .68 * cap) else "#101517"
            label = f"{val:.2f}" if unit == "m/s" else f"{val:.0f}"
            ax.text(j, i, label if np.isfinite(val) else "–", ha="center", va="center", fontsize=8.5,
                    color=text_color)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def offsets_figure(path, offsets, selected):
    gaps = sorted(offsets[selected])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), layout="constrained")
    fig.suptitle("Q1 tracking versus separation between travel and facing commands",
                 fontsize=16, fontweight="semibold")
    fig.supxlabel("Absolute gap between the two commanded directions (deg)  •  Four speeds pooled", fontsize=10)
    for ax, (metric, title, unit) in zip(axes.flat, PLOTS):
        for mode, color, symbol in [(BASELINE, "#56758b", "o"), (selected, "#b45309", "D")]:
            values = [axis_values(offsets[mode][gap], metric, unit) for gap in gaps]
            ax.plot(gaps, values, marker=symbol, label=DISPLAY[mode], color=color, linewidth=1.8, markersize=4.8)
        ax.set(title=title, ylabel=unit, xticks=gaps, ylim=(-3, 103) if unit == "%" else (0, None))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.23)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def metric_cells(row):
    return [
        fmt(row["direction_mae_deg"], 1), fmt(row["face_mae_deg"], 1), fmt(row["speed_mae_m_s"]),
        fmt(row["velocity_rmse_m_s"]), f'{row["surviving_episodes"]}/{row["episodes"]}',
        percent(row["direction_coverage"]), percent(row["joint_tracking_fraction"]),
    ]


METRIC_HEADERS = [
    "行进角 MAE °", "朝向 MAE °", "速率 MAE m/s", "二维速度 RMSE m/s", "存活/回合",
    "行进角有效帧", "同时达标帧",
]
SCENARIOS = {
    "fixed": "固定双指令", "face_change": "仅改变身体朝向", "travel_change": "仅改变行进方向",
    "turn_in_place": "原地转向",
}


def render(run, parent, summary, metadata, rows, offsets):
    selected = summary["selected_face_controller"]
    holdout = summary["holdout"]

    def link(path):
        return os.path.relpath(run / path, parent)

    def number_list(values):
        return "、".join(f"{v:g}" for v in values)

    speeds = metadata["holdout_speeds_m_s"]
    bearings = metadata["holdout_bearings_deg"]
    active = holdout[selected]["fixed"]
    old = holdout[BASELINE]["fixed"]
    by_speed = grouped([row for row in rows[selected] if row["scenario"] == "fixed"],
                       lambda row: row["target_speed_m_s"])
    by_gap = offsets[selected]
    low_speed, high_speed = min(by_speed), max(by_speed)
    lines = [
        "## 独立行进方向与身体朝向",
        "",
        f"留出集覆盖 **{active['episodes']:,} 个固定行进回合**，另外测试原地转向、只改变身体朝向和只改变行进方向。"
        f"朝向闭环使用开发集选出的 `{selected}`。固定指令下，朝向 MAE 为 **{fmt(active['face_mae_deg'], 1)}°**"
        f"（行进基线 **{fmt(old['face_mae_deg'], 1)}°**），行进角 MAE **{fmt(active['direction_mae_deg'], 1)}°**"
        f"（基线 **{fmt(old['direction_mae_deg'], 1)}°**），二维速度 RMSE **{fmt(active['velocity_rmse_m_s'])} m/s**"
        f"（基线 **{fmt(old['velocity_rmse_m_s'])} m/s**），全程存活率 **{percent(active['survived'])}**"
        f"（基线 **{percent(old['survived'])}**）。",
        "",
        f"主要短板是同时跟踪两条指令。同向、横移和倒走指令的同时达标帧占比分别为 "
        f"**{percent(by_gap[0]['joint_tracking_fraction'])}、{percent(by_gap[90]['joint_tracking_fraction'])}、"
        f"{percent(by_gap[180]['joint_tracking_fraction'])}**。速度指令从 {low_speed:g} 增到 {high_speed:g} m/s 时，"
        f"朝向 MAE 从 {fmt(by_speed[low_speed]['face_mae_deg'], 1)}°"
        f"升到 {fmt(by_speed[high_speed]['face_mae_deg'], 1)}°。",
        "",
        f"- 速度取 {number_list(speeds)} m/s。行进方向 `target_dir` 和骨盆朝向 `face_dir` 分别取 "
        f"{number_list(bearings)}° 并全交叉。两种角度都是相对 reset 骨盆朝向的偏角，回合内对应固定世界方向。",
        f"- 使用同一个冻结 Q1 actor（{metadata['train_status']['learner_updates']:,} 次更新），平地 MuJoCo，"
        f"GPU {metadata['gpu']}。开发集 seeds 为 {number_list(metadata['development_seeds'])}，"
        f"留出集 seeds 为 {number_list(metadata['holdout_seeds'])}。",
        "- `calibrated_mix` 只读行进命令。每个相同的行进命令和初态只跑一次物理回合，"
        "再计算它对各个 `face_dir` 的朝向误差。生存和速度统计按相同的指令网格配对，"
        f"基线共有 {holdout[BASELINE]['simulations']} 条独立物理轨迹。",
        "- 新方案使用 pelvis 平面速度、骨盆直立度和 yaw 角速度计算 replay reward，"
        "沿用逆温度 10 聚合 latent。调度器将身体朝向误差变成目标 yaw 角速度 "
        "`clip(2 × wrap(face_yaw − pelvis_yaw), −2, 2)`，角度用弧度。"
        "`joint_yaw_rate` 直接查速度、行进方向和 yaw 速率表。"
        "`turn_delta` 将目标 yaw 速率与零 yaw 速率的 latent 差值乘 0.85，加到原行进 latent。",
        "- 固定指令和原地转向各 5 s，误差跳过前 1.5 s。变指令各段跳过前 0.4 s。"
        "骨盆低于 0.24 m 或躯干朝上分量低于 0.5 持续 0.2 s 即记为跌倒。"
        "存活按完整回合统计，跌倒及之后的速度计为零。",
        "- 行进角 MAE 是 pelvis 速度向量与 `target_dir` 的夹角，使用未跌倒且实速达到 "
        "`max(0.10 m/s, 25% × 目标速度)` 的帧。朝向 MAE 是 pelvis yaw 对 `face_dir` 的环绕绝对误差，"
        "使用未跌倒帧。误差先按回合或片段计算，再等权平均。"
        "两项同时达标要求未跌倒、行进角 ≤25°、朝向误差 ≤20°、"
        "速率误差 ≤max(0.20 m/s, 25% × 目标速度)。零速试验只计朝向和速率条件。",
        "",
        "### 留出集",
        "",
        *table(["场景", "控制器", *METRIC_HEADERS], [
            [label, f"`{mode}`", *metric_cells(holdout[mode][scenario])]
            for scenario, label in SCENARIOS.items() for mode in (BASELINE, selected)
        ]),
        "下面按 `target_dir` × `face_dir` 展开，四档速度等权，每格 16 回合。",
        "",
        f"![不同目标行进和身体朝向下的跟踪误差、存活与同时达标率]({link('figures/target_face_matrix.png')})",
        "",
        "### 行进方向与身体朝向的夹角",
        "",
        "0° 表示朝着要走的方向，90° 表示横移，180° 表示背朝行进方向。"
        "夹角曲线使用固定指令回合。上面的热图保留左右方向与起始朝向的差异。",
        "",
        f"![随两个方向指令夹角变化的跟踪误差与存活率]({link('figures/relative_heading.png')})",
        "",
        *table(["指令夹角 °", *METRIC_HEADERS], [
            [gap, *metric_cells(member)] for gap, member in sorted(offsets[selected].items())
        ]),
        *table(["目标速度 m/s", *METRIC_HEADERS], [
            [f"{speed:g}", *metric_cells(member)] for speed, member in sorted(by_speed.items())
        ]),
        "### 独立改变其中一条指令",
        "",
        "只统计第一次切换到 ±90° 的片段。存活表示该段结束时仍未跌倒，"
        "两种测试的另一条方向指令保持为 0°。",
        "",
        *table(["场景", "控制器", *METRIC_HEADERS], [
            [SCENARIOS[scenario], f"`{mode}`", *metric_cells(summarize([
                row for row in rows[mode] if row["scenario"] == scenario and row["segment"] == 1
            ]))]
            for scenario in ("face_change", "travel_change") for mode in (BASELINE, selected)
        ]),
        "### 开发集选择",
        "",
        "每段损失沿用前文的速度、低推进和跌倒项，再加 `0.7 × 朝向误差 / 90°`，"
        "其中跌倒帧的朝向误差按 180° 计。固定、仅朝向切换、仅行进切换、原地转向的权重分别为 "
        "65%、12.5%、12.5%、10%。在两个支持朝向指令的控制器中选损失较低者，再跑留出集。",
        "",
        *table(["控制器", "选择损失", "固定行进角 °", "固定朝向角 °", "固定速度 MAE m/s", "固定存活/回合"], [
            [f"`{mode}`", fmt(data["loss"]), fmt(data["fixed"]["direction_mae_deg"], 1),
             fmt(data["fixed"]["face_mae_deg"], 1), fmt(data["fixed"]["speed_mae_m_s"]),
             f'{data["fixed"]["surviving_episodes"]}/{data["fixed"]["episodes"]}']
            for mode, data in summary["development"].items()
        ]),
        f"[按速度与夹角的汇总]({link('metrics/by_speed_and_offset.csv')}) · "
        f"[朝向闭环逐回合 CSV]({link(f'metrics/holdout_{selected}.csv')}) · "
        f"[行进基线逐回合 CSV]({link(f'metrics/holdout_{BASELINE}.csv')}) · "
        f"[评估配置]({link('metadata.json')}) · [完整汇总]({link('metrics/summary.json')})",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--append-to", type=Path, help="Insert or refresh this section in the existing steer report")
    args = parser.parse_args()
    run = args.run.resolve()
    summary = json.loads((run / "metrics/summary.json").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    selected = summary["selected_face_controller"]
    rows = {mode: read_rows(run / f"metrics/holdout_{mode}.csv") for mode in (BASELINE, selected)}
    fixed = {mode: [row for row in data if row["scenario"] == "fixed"] for mode, data in rows.items()}
    figure_dir = run / "figures"
    figure_dir.mkdir(exist_ok=True)
    cells = grouped(fixed[selected], lambda row: (row["target_dir_deg"], row["face_dir_deg"]))
    offsets = {mode: grouped(data, lambda row: abs(row["face_minus_travel_deg"])) for mode, data in fixed.items()}
    matrix_figure(figure_dir / "target_face_matrix.png", metadata["holdout_bearings_deg"], cells, selected,
                  metadata["holdout_speeds_m_s"])
    offsets_figure(figure_dir / "relative_heading.png", offsets, selected)
    speed_rows = []
    for mode, data in fixed.items():
        groups = grouped(data, lambda row: (row["target_speed_m_s"], abs(row["face_minus_travel_deg"])))
        speed_rows.extend(
            {"controller": mode, "target_speed_m_s": speed, "abs_face_minus_travel_deg": gap, **values}
            for (speed, gap), values in sorted(groups.items())
        )
    save_rows(run / "metrics/by_speed_and_offset.csv", speed_rows)
    (run / "report.md").write_text(
        "# Q1 BFM-Zero 双方向评估\n\n" + render(run, run, summary, metadata, rows, offsets)
    )
    if args.append_to:
        report = args.append_to.resolve()
        old = report.read_text()
        start, end = "<!-- q1-steer-face:start -->", "<!-- q1-steer-face:end -->"
        section = f"{start}\n" + render(run, report.parent, summary, metadata, rows, offsets) + f"\n{end}\n\n"
        if start in old and end in old:
            before, rest = old.split(start, 1)
            _, after = rest.split(end, 1)
            updated = before + section + after.lstrip("\n")
        elif "## 开发集组合筛选" in old:
            updated = old.replace("## 开发集组合筛选", section + "## 开发集组合筛选", 1)
        else:
            updated = old.rstrip() + "\n\n" + section
        temp = report.with_suffix(".md.tmp")
        temp.write_text(updated)
        temp.replace(report)
        print(report)
    print(run / "report.md")


if __name__ == "__main__":
    main()
