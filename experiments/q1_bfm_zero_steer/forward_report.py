"""Publish aligned Q1 steering reward and controller comparisons."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import code, fmt, percent, table


BASELINE = "baseline"
TRAVEL_ONLY = "travel_only"
GROUPS = {"fixed": "同向稳速", "dynamic": "同向动态", "zero": "原地转向", "hard": "侧移、倒走及朝向分离"}
PHASES = {
    "reward": "Reward 对照", "scheduler": "调度器对照",
    "calibration": "速度标定对照", "refinement": "转弯降速对照", "standstill": "原地转向复核",
}
MODE_TITLES = {BASELINE: "Original turn delta", TRAVEL_ONLY: "Travel only"}
PROFILE_TITLES = {"speed_ramp": "起步、加速与停步", "brake_restart": "制动与再起步",
                  "turn_left": "左转与变速", "turn_right": "右转与变速"}
REWARDS = (
    ("product", "U × g × V × Y"),
    ("yaw_floor_50", "U × g × V × (0.5 + 0.5 × Y)"),
    ("yaw_floor_70", "U × g × V × (0.7 + 0.3 × Y)"),
    ("additive_70", "U × g × (0.7 × V + 0.3 × Y)"),
    ("torso_product", "乘法组合，速度信号使用 torso 子树质心速度"),
)
COLORS = {BASELINE: "#597087", TRAVEL_ONLY: "#a16207"}
FIGURES = ("aligned_tracking.png", "response_and_high_speed.png")
START_MARKER = "<!-- q1-steer-aligned:start -->"
END_MARKER = "<!-- q1-steer-aligned:end -->"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def avg_field(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    return mean(values) if values else None


def by_speed(rows, group):
    groups = defaultdict(list)
    for row in rows:
        if row["group"] == group:
            groups[float(row["target_speed_m_s"])].append(row)
    return dict(sorted(groups.items()))


def label(mode, winner):
    return MODE_TITLES.get(mode, f"{mode} (selected)" if mode == winner else mode)


def axis_style(ax, title, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#cbd5e1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def speed_curve(ax, rows, group, field, mode, winner, scale=1.0):
    values = [(speed, avg_field(samples, field)) for speed, samples in by_speed(rows, group).items()]
    if not values:
        return
    ax.plot(
        [speed for speed, _ in values],
        [np.nan if val is None else scale * val for _, val in values],
        marker="D" if mode == winner else "o", markersize=4, linewidth=1.8,
        label=label(mode, winner), color=COLORS.get(mode, "#087f8c"),
    )


def target_line(ax, rows, group):
    speeds = [speed for mode_rows in rows.values() for speed in by_speed(mode_rows, group)]
    if speeds:
        bounds = (min(speeds), max(speeds))
        ax.plot(bounds, bounds, color="#475569", linewidth=1, linestyle="--", label="Target")
        ax.set_ylim(top=max(ax.get_ylim()[1], 1.04 * bounds[1]))
        ax.legend(loc="upper left", fontsize=8, frameon=False)


def fixed_figure(path, rows, winner):
    panels = (
        ("progress_m_s", "Speed along command", "m/s", 1),
        ("velocity_rmse_m_s", "Planar velocity RMSE", "m/s", 1),
        ("face_mae_deg", "Pelvis heading MAE", "deg", 1),
        ("direction_mae_deg", "Travel direction MAE", "deg", 1),
        ("joint_tracking_fraction", "All tracking conditions met", "% of frames", 100),
        ("survived", "Full-episode survival", "% of episodes", 100),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.1), layout="constrained")
    fig.suptitle("Q1 aligned forward steering on held-out commands", fontsize=16, fontweight="semibold")
    fig.supxlabel("Commanded speed (m/s)", fontsize=10)
    for ax, (field, title, unit, scale) in zip(axes.flat, panels):
        for mode, route in rows.items():
            speed_curve(ax, route, "fixed", field, mode, winner, scale)
        axis_style(ax, title, unit)
        if scale == 100:
            ax.set_ylim(-3, 103)
        else:
            ax.set_ylim(bottom=0)
    target_line(axes[0, 0], rows, "fixed")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def response_figure(path, rows, holdout, winner):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.1), layout="constrained")
    fig.suptitle("Q1 command switches and high-speed straight runs", fontsize=16, fontweight="semibold")
    modes = list(rows)
    groups = tuple(name for name in ("dynamic", "zero") if all(name in holdout[m]["groups"] for m in modes))
    ticks = np.arange(len(groups))
    width = 0.72 / len(modes)
    fields = ("response_rate", "response_capped_s")
    for i, mode in enumerate(modes):
        blocks = [holdout[mode]["groups"][name] for name in groups]
        positions = ticks + (i - (len(modes) - 1) / 2) * width
        for ax, field, scale in zip(axes[0], fields, (100, 1)):
            values = [block.get(field) for block in blocks]
            ax.bar(
                positions, [np.nan if value is None else scale * value for value in values], width=width,
                label=label(mode, winner), color=COLORS.get(mode, "#087f8c"),
            )
        speed_curve(axes[1, 0], rows[mode], "stress", "progress_m_s", mode, winner)
        speed_curve(axes[1, 1], rows[mode], "stress", "survived", mode, winner, 100)
    categories = {"dynamic": "Aligned changes", "zero": "Turn in place"}
    for ax in axes[0]:
        ax.set_xticks(ticks, [categories[group] for group in groups])
    axis_style(axes[0, 0], "Settled for at least 0.20 s", "% of commands")
    axis_style(axes[0, 1], "Time to settle, capped at command end", "s")
    axis_style(axes[1, 0], "High-speed progress along command", "m/s")
    axis_style(axes[1, 1], "High-speed full-episode survival", "% of episodes")
    for ax in axes[1]:
        ax.set_xlabel("Commanded speed (m/s)")
    axes[0, 0].set_ylim(0, 105)
    axes[1, 1].set_ylim(-3, 103)
    target_line(axes[1, 0], rows, "stress")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def metrics(block):
    return [
        fmt(block.get("velocity_rmse_m_s")),
        fmt(block.get("direction_mae_deg"), 1),
        fmt(block.get("face_mae_deg"), 1),
        percent(block.get("joint_tracking_fraction")),
        f'{block["surviving_episodes"]}/{block["episodes"]}',
        percent(block.get("response_rate")),
        fmt(block.get("response_s"), 2),
        fmt(block.get("response_capped_s"), 2),
    ]


METRIC_HEADINGS = [
    "平面速度 RMSE m/s", "行进角 MAE °", "朝向 MAE °", "同时达标帧", "存活回合",
    "达标指令", "成功时达标用时 s", "计入失败用时 s",
]


def stress_table(rows):
    output = []
    for mode, mode_rows in rows.items():
        for speed, samples in by_speed(mode_rows, "stress").items():
            # Stress cases have one fixed-speed command per episode.
            survived = sum(int(row["survived"]) for row in samples)
            output.append([
                code(mode), f"{speed:g}", fmt(avg_field(samples, "mean_speed_m_s")),
                fmt(avg_field(samples, "progress_m_s")), fmt(avg_field(samples, "velocity_rmse_m_s")),
                fmt(avg_field(samples, "face_mae_deg"), 1), f"{survived}/{len(samples)}",
            ])
    return table(
        ["方案", "指令 m/s", "实速 m/s", "沿指令推进 m/s", "平面速度 RMSE m/s", "朝向 MAE °", "存活回合"],
        output,
    )


def dynamic_table(rows):
    output = []
    for mode, mode_rows in rows.items():
        profiles = defaultdict(list)
        for row in mode_rows:
            if row["group"] == "dynamic":
                profiles[row["scenario"]].append(row)
        for name, samples in profiles.items():
            final_segments = {row["episode"]: row for row in samples}
            survived = sum(int(row["survived"]) for row in final_segments.values())
            response_count = sum(row["response_s"] != "" for row in samples)
            output.append([
                PROFILE_TITLES.get(name, name), code(mode), f"{response_count}/{len(samples)}",
                fmt(avg_field(samples, "response_capped_s"), 2),
                fmt(avg_field(samples, "velocity_rmse_m_s")),
                percent(avg_field(samples, "joint_tracking_fraction")),
                f"{survived}/{len(final_segments)}",
            ])
    return table(
        ["动态场景", "方案", "达标指令", "计入失败用时 s", "平面速度 RMSE m/s", "同时达标帧", "存活回合"],
        output,
    )


def render(run, parent, summary, meta, rows, speed_probe=None):
    def link(path):
        return os.path.relpath(run / path, parent)

    winner = summary["winner"]
    results = summary["holdout"]
    fixed = results[winner]["groups"]["fixed"]
    dynamic = results[winner]["groups"]["dynamic"]
    baseline = results[BASELINE]["groups"]
    settings = results[winner]
    texts = [
        "## 同向正向跑的 reward 与调度器优化",
        "",
        f"开发集入选 **{code(winner)}**。独立留出集上，同向稳速和动态指令的同时达标帧占比为 "
        f"**{percent(fixed['joint_tracking_fraction'])}** 和 **{percent(dynamic['joint_tracking_fraction'])}**，"
        f"原朝向闭环分别为 **{percent(baseline['fixed']['joint_tracking_fraction'])}** 和 "
        f"**{percent(baseline['dynamic']['joint_tracking_fraction'])}**。",
        "",
        f"入选方案使用 {code(settings['reward'])} reward 和 {code(settings['scheduler'])} 调度器。",
        "",
        "主选型使行进方向和身体目标朝向一致，覆盖稳速、起步、变速、制动和转弯。"
        "Reward 对照共享调度器与后继样本，随后在入选 reward 的 latent 表上比较调度器。"
        "侧移、倒走、朝向分离和高速压力测试作为额外诊断。",
        "",
        "同向稳速和动态的选型权重分别为 55% 和 45%。每段结合同时达标帧比例、按目标速率归一化的"
        "平面速度 RMSE、达标用时与跌倒率。达标要求身体朝向误差 ≤20°，行进角误差 ≤25°，"
        "速率误差 ≤max(0.20 m/s, 25% × 目标速度)，机器人仍然存活。零速指令使用朝向和速率条件。"
        "达标用时从外部指令切换开始，取首次连续保持达标 0.20 s 的起始时刻。"
        "失败指令在平均用时中按指令持续时间计入，成功用时单独汇报。",
        "",
    ]
    if settings.get("pace"):
        texts.extend(table(
            ["外部速度指令 m/s", "对应 latent 查表速度 m/s"],
            [(f"{command:g}", f"{prompt:g}") for command, prompt in zip(meta["aligned_speeds_m_s"], settings["pace"])],
        ))
    if "refinement" in summary["selection"]:
        texts.extend([
            "转弯降速对照仅用于行进与朝向目标接近的命令，比较三个降速幅度。"
            "入选需要开发集综合损失改善、固定指令同时达标帧下降不超过 2 个百分点，并保持动态存活率。",
            "",
        ])
    if settings.get("governor"):
        governor = settings["governor"]
        params = meta["alignment_governors"][governor]
        texts.extend([
            f"调度器使用 {code(governor)}。在同向指令下，朝向误差超过 {params['begin_deg']:g}° 开始降速，"
            f"达到 {params['full_deg']:g}° 时速度为原指令的 {params['min_fraction']:.0%}。",
            "",
        ])
    if "standstill" in summary["selection"]:
        adopted = "入选配置启用该分支。" if settings.get("stationary_original") else "入选配置沿用本轮的转速表。"
        texts.extend([
            "原地转向复核单独比较旧版平移抑制与转速 latent。零速分支保留原来的转向增益和滤波。"
            + adopted,
            "",
        ])
    status = meta.get("train_status") or {}
    if status.get("learner_updates") is not None:
        texts.extend([f"所有方案使用同一个冻结 Q1 actor（{status['learner_updates']:,} 次更新）。", ""])
    for key, display in [("development_seeds", "开发集"), ("holdout_seeds", "留出集")]:
        if key in meta:
            texts.append(f"- {display} reset seeds 为 " + "、".join(map(str, meta[key])) + "。")
    texts.extend([
        "",
        "### 同向测试留出集",
        "",
        *table(["场景", "方案", *METRIC_HEADINGS], [
            [GROUPS[group], code(mode), *metrics(entry["groups"][group])]
            for group in ("fixed", "dynamic", "zero")
            for mode, entry in results.items()
            if group in entry["groups"]
        ]),
        f"![按指令速度比较同向跑步表现]({link('figures/' + FIGURES[0])})",
        "",
        f"![指令切换达标率、用时和高速直行曲线]({link('figures/' + FIGURES[1])})",
        "",
        *dynamic_table(rows),
        "### 高速与困难动作诊断",
        "",
        *stress_table(rows),
        *table(["困难场景", "方案", "存活回合", "平面速度 RMSE m/s", "朝向 MAE °", "同时达标帧"], [
            [GROUPS["hard"], code(mode), f'{block["surviving_episodes"]}/{block["episodes"]}',
             fmt(block.get("velocity_rmse_m_s")), fmt(block.get("face_mae_deg"), 1),
             percent(block.get("joint_tracking_fraction"))]
            for mode, entry in results.items()
            if (block := entry["groups"].get("hard"))
        ]),
        "### 开发集对照",
        "",
        "U 是姿态得分，g 是正向推进门，V 是平面速度匹配分，Y 是 yaw rate 匹配分。"
        "速度匹配分沿目标方向与横向分别计算误差。除质心速度对照之外，速度信号统一使用 pelvis 平面速度。"
        "所有 latent 表使用同一聚合逆温度 10，零速均使用对应速度信号的平移抑制和转速匹配。",
        "",
        *table(["候选 reward", "移动时的组合"], [[code(name), formula] for name, formula in REWARDS]),
        *table(["阶段", "方案", "Reward", "调度器", "综合损失 ↓", "稳速达标帧", "动态达标帧",
                "动态达标指令", "动态存活"], [
            [PHASES.get(phase, phase), code(mode), code(entry["reward"]), code(entry["scheduler"]), fmt(entry["score"]),
             percent(entry["groups"]["fixed"].get("joint_tracking_fraction")),
             percent(entry["groups"]["dynamic"].get("joint_tracking_fraction")),
             percent(entry["groups"]["dynamic"].get("response_rate")),
             percent(entry["groups"]["dynamic"].get("survived"))]
            for phase, entries in summary["selection"].items()
            for mode, entry in sorted(entries.items(), key=lambda item: item[1]["score"])
        ]),
        f"[完整汇总]({link('metrics/summary.json')}) · [实验参数]({link('metadata.json')}) · "
        + " · ".join(f"[{mode} 逐段记录]({link(f'metrics/holdout_{mode}.csv')})" for mode in rows),
        "",
    ])
    if (run / "metrics/replay_support.json").is_file():
        texts.append(f"[推断样本覆盖与有效样本数]({link('metrics/replay_support.json')})")
        texts.append("")
    if speed_probe is not None:
        probe_path = os.path.relpath(speed_probe / "report.md", parent)
        texts += [
            "### 高速持续能力复核", "",
            "用独立初态进行 6 秒直行验证。2.5 和 3 m/s 使用 replay 推断候选作为有界 CEM 的初值，"
            "4 和 5 m/s 比较推断候选。结果单独记录平均推进、最佳对齐 1 秒速度、朝向误差与存活。",
            "",
            f"[高速 latent 搜索报告]({probe_path})", "",
        ]
    return "\n".join(texts)


def update_report(report, section):
    previous = report.read_text()
    marked_section = f"{START_MARKER}\n{section.rstrip()}\n{END_MARKER}"
    if START_MARKER in previous or END_MARKER in previous:
        before, _, rest = previous.partition(START_MARKER)
        _, marker, after = rest.partition(END_MARKER)
        if not marker:
            raise ValueError(f"Incomplete aligned-steering section in {report}")
        updated = before + marked_section + after
    else:
        trailing_newlines = len(previous) - len(previous.rstrip("\n"))
        updated = previous + "\n" * max(0, 2 - trailing_newlines) + marked_section + "\n"
    temporary = report.with_name(f".{report.name}.forward.tmp")
    temporary.write_text(updated)
    temporary.replace(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--append-to", type=Path, help="Insert or refresh this section in a steering report")
    parser.add_argument("--speed-probe", type=Path, help="Completed forward CEM diagnostics directory")
    args = parser.parse_args()
    run = args.run.resolve()
    speed_probe = args.speed_probe.resolve() if args.speed_probe else None
    if speed_probe and not (speed_probe / "report.md").is_file():
        parser.error("--speed-probe must contain report.md")
    summary = json.loads((run / "metrics/summary.json").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    holdout, winner = summary["holdout"], summary["winner"]
    order = [mode for mode in dict.fromkeys((BASELINE, winner, TRAVEL_ONLY)) if mode in holdout]
    rows = {mode: read_rows(run / f"metrics/holdout_{mode}.csv") for mode in order}
    figure_dir = run / "figures"
    figure_dir.mkdir(exist_ok=True)
    fixed_figure(figure_dir / FIGURES[0], rows, winner)
    response_figure(figure_dir / FIGURES[1], rows, holdout, winner)
    report = run / "report.md"
    report.write_text("# Q1 BFM-Zero 同向转向实验\n\n" + render(run, run, summary, metadata, rows, speed_probe))
    if args.append_to and args.append_to.resolve() != report:
        previous = args.append_to.resolve()
        update_report(previous, render(run, previous.parent, summary, metadata, rows, speed_probe))
        print(previous)
    print(report)


if __name__ == "__main__":
    main()
