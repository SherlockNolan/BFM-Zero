"""Summarize zero-shot Q1 soccer results and plot physical contact diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASE_TITLES = {
    "air": "空踢",
    "static_full": "静止球，全片段",
    "static_pre": "静止球，提前 0.8 s",
    "static_late": "静止球，提前 0.24 s",
    "static_offset": "静止球，小范围偏移",
    "rolling": "来球，0.5–0.8 m/s",
    "aligned_pre": "对齐静止球，提前 0.8 s",
    "aligned_late": "对齐静止球，提前 0.24 s",
}
CASE_PLOT = (
    "Static\nfull", "Static\n0.8 s lead", "Static\n0.24 s lead", "Static\noffset", "Rolling\n0.5–0.8 m/s",
    "Aligned\n0.8 s lead", "Aligned\n0.24 s lead",
)
METHOD_TITLES = {
    "sequence_3": "逐帧前视 3",
    "sequence_10": "逐帧前视 10",
    "strike_mean": "参考击球固定 latent",
    "replay_reward": "replay reward 固定 latent",
    "stand": "站立 latent",
}


def read_rows(path):
    with path.open() as handle:
        raw = list(csv.DictReader(handle))
    return [
        {
            key: (value == "True" if value in ("True", "False") else None if not value else
                  value if key in ("case", "method", "clip", "group", "first_contact_parts", "requested_foot") else
                  float(value))
            for key, value in row.items()
        }
        for row in raw
    ]


def median_field(rows, field, scale=1.):
    values = [row[field] for row in rows if row[field] is not None]
    return f"{np.median(values) * scale:.3f}" if values else "—"


def plot_report(summary, rows, out):
    panels = [(case, title) for case, title in zip(list(CASE_TITLES)[1:], CASE_PLOT, strict=True) if case in summary]
    if not panels:
        return
    cases, labels = zip(*panels, strict=True)
    fig, (ax, dist) = plt.subplots(1, 2, figsize=(14.5, 4.8), width_ratios=[1.55, 1])
    x = np.arange(len(labels))
    for i, (field, color, title) in enumerate(zip(
        ("touched", "correct", "balanced_directed", "hit_goal"),
        ("#8c9bab", "#3377aa", "#209780", "#d87830"),
        ("Any robot contact", "Expected foot first", "Directed and balanced", "Goal plane hit"),
        strict=True,
    )):
        values = np.array([summary[case]["sequence_3"][field] for case in cases])
        totals = np.array([summary[case]["sequence_3"]["valid"] for case in cases])
        ax.bar(x + (i - 1.5) * .19, values / np.maximum(totals, 1) * 100, width=.18, color=color, label=title)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Valid episodes (%)")
    ax.set_title("Frozen BFM · 3-frame reference prompts", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_ylim(0, 100)
    colors = {"paid_standard": "#23679b", "paid_stylized": "#c45730", "cmu": "#279076"}
    group_names = {"paid_standard": "PAiD standard", "paid_stylized": "PAiD stylized", "cmu": "CMU"}
    for group in colors:
        sample = [row for row in rows if row["method"] == "sequence_3" and row["group"] == group
                  and row["case"] in ("static_pre", "static_late") and not row["initial_overlap"]
                  and row["reference_min_gap_m"] is not None and row["min_striking_foot_gap_m"] is not None]
        if sample:
            dist.scatter([100 * row["reference_min_gap_m"] for row in sample],
                         [100 * row["min_striking_foot_gap_m"] for row in sample],
                         alpha=.65, s=22, color=colors[group], label=group_names[group])
    dist.axvline(.1, color="#777", linewidth=1, linestyle="--")
    dist.axhline(.1, color="#777", linewidth=1, linestyle="--")
    dist.set_xlabel("Kinematic reference · closest gap (cm)")
    dist.set_ylabel("Frozen BFM · closest gap (cm)")
    dist.set_title("Striking foot to ball near planned strike", loc="left", fontweight="bold")
    dist.legend(frameon=False, fontsize=9)
    for axis in (ax, dist):
        axis.grid(axis="y", alpha=.20)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (out / "plots").mkdir(exist_ok=True)
    fig.savefig(out / "plots/contact_and_gap.png", dpi=180)
    plt.close(fig)


def write_report(out, summary, rows, meta, cfg):
    lines = [
        "# Q1 BFM-Zero 踢球零样本评估",
        "",
        f"冻结 Q1 actor 来源为 {meta['export_manifest']['train_status']['learner_updates']:,} 次 learner 更新。"
        f"共 {len(meta['reference_clips'])} 条参考和 {len(cfg['seeds'])} 个配对 reset seed，实际执行 {len(rows)} 个物理回合。"
        f"控制 {1 / cfg['control_dt']:.0f} Hz，物理 {1 / cfg['physics_dt']:.0f} Hz。"
        "使用纯参考推断、单状态 reward 推断和站立对照。",
        "",
        "场景使用修复后的 Q1 MJCF 与 BFM 原有 PD，追加 HumanoidSoccer Q1 MuJoCo 球体设置。"
        f"球质量 {cfg['ball_mass_kg']} kg、半径 {cfg['ball_radius_m']} m。"
        f"目标门线在 X={cfg['goal_xy_m'][0]:g} m，宽 {2 * cfg['goal_half_width_m']:g} m。",
        "",
    ]
    if "aligned_pre" in summary and "aligned_late" in summary:
        early, late = (summary[case]["sequence_3"] for case in ("aligned_pre", "aligned_late"))
        lines += [
            f"对齐球位上，同一批动作与 seed 从击球前 0.8 秒接管时，"
            f"有 {early['balanced_directed']}/{early['valid']} 次定向击球且保持短时稳定。"
            f"把接管点移到击球前 0.24 秒后，结果为 {late['balanced_directed']}/{late['valid']}。"
            "两个条件均从参考关节角、根部姿态和对应速度起步。"
            "结果表明冻结策略能从部分已准备好的状态完成摆腿和触球，接近阶段的跟踪会明显降低成功率。",
            "",
        ]
    lines += [
        "| 场景 | latent | 有效回合 | 任意碰球 | 指定脚先碰 | 定向 | 定向且稳定 | 过门线 | 全程未倒 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, data in summary.items():
        for method, stats in data.items():
            counts = [str(stats[key]) if case != "air" or key == "survived" else "—"
                      for key in ("touched", "correct", "directed", "balanced_directed", "hit_goal", "survived")]
            lines.append(f"| {CASE_TITLES[case]} | {METHOD_TITLES[method]} | {stats['valid']}/{stats['episodes']} | "
                         + " | ".join(counts) + " |")
    lines += [
        "",
        f"定向击球要求指定脚首次接触，随后 {cfg['outgoing_window_s']:g} s 内沿目标速度 "
        f"> {cfg['min_target_speed_m_s']:g} m/s，沿目标增量 ≥ {cfg['min_target_speed_gain_m_s']:g} m/s，"
        f"方向误差 ≤ {cfg['max_outgoing_error_deg']:g}°。稳定要求触球后继续运行至少 {cfg['post_contact_balance_s']:g} s。",
        "过门线使用实际球轨迹。有效回合排除了 reset 时机器人与球穿插的场景。",
        "",
        "## 关键诊断",
        "",
        "下表使用前视 3 帧的逐帧参考 latent。几何可达表示原参考的击球脚在标注击球时段内到达球面，"
        "用来检查球位与模型碰撞体。脚球间隙为窗口内最小有符号距离的中位数。",
        "",
        "| 场景 | 原参考几何可达 | 实际脚球间隙 cm | 击球段关节 RMSE rad |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case, methods in summary.items():
        valid = [r for r in rows if r["case"] == case and r["method"] == "sequence_3" and not r["initial_overlap"]]
        stats = methods["sequence_3"]
        expected = f"{stats['reference_reachable']}/{stats['valid']}" if case != "air" else "—"
        lines.append(f"| {CASE_TITLES[case]} | {expected} | {median_field(valid, 'min_striking_foot_gap_m', 100)} | "
                     f"{median_field(valid, 'strike_joint_rmse_rad')} |")
    lines.append("")
    if (out / "plots/contact_and_gap.png").is_file():
        lines += ["![接触结果及击球脚间隙](plots/contact_and_gap.png)", ""]
    aligned = [r for r in meta.get("geometry_alignment", {}).values() if r["accepted"]]
    if aligned:
        lines += [
            f"对齐对照中，{len(aligned)}/{len(meta['reference_clips'])} 条参考在旧球位周围 "
            f"{cfg['alignment_radius_m']:.2f} m 内有可用球位。"
            f"球位调整中位数 {100 * np.median([entry['translation_m'] for entry in aligned]):.1f} cm。"
            "根据运动学参考的首次接触挑选最近的可用球位，且要求指定脚正向摆动。"
            "该过程不调用 actor，没有用闭环结果筛选球位。",
            "",
        ]
    if (out / "metrics/scene_audit.json").is_file():
        audit = json.loads((out / "metrics/scene_audit.json").read_text())
        nominal = audit["nominal_static_geometry"]
        clean = sum(x["first_reference_overlap"] is not None
                    and x["first_reference_overlap"]["body_parts"] == [f"{x['leg']}_ankle_roll_link"]
                    for x in nominal.values())
        max_error = max(x["arrival_error_m"] for x in audit["free_roll"])
        lines += [
            f"原球位几何核对中，{clean}/{len(nominal)} 条参考由标注击球脚单独产生第一次穿入。"
            f"自由滚动台架的到达位置最大误差 {1000 * max_error:.2f} mm。"
            " [几何与自由滚动核对](metrics/scene_audit.json)",
            "",
        ]
    hits = sorted(
        [row for row in rows if row["balanced_directed"]],
        key=lambda row: (row["hit_goal"], row["target_speed_m_s"]), reverse=True,
    )
    if hits:
        lines += ["## 代表性有效击球", "",
                  "| 回合 | 场景 | latent | 动作 | 腿 | 出球 m/s | 方向误差 | 过门线 |",
                  "| --- | --- | --- | --- | --- | ---: | ---: | --- |"]
        for row in hits[:8]:
            lines.append(f"| {int(row['episode'])} | {CASE_TITLES[row['case']]} | {METHOD_TITLES[row['method']]} | "
                         f"`{row['clip']}` | {row['requested_foot']} | {row['output_speed_m_s']:.2f} | "
                         f"{row['angular_error_deg']:.1f}° | {'是' if row['hit_goal'] else '否'} |")
        lines.append("")
    if (out / "videos/paired_static_kick.mp4").is_file():
        lines += ["[同一动作在两个接管时刻的物理回放](videos/paired_static_kick.mp4)", ""]
    lines += ["[逐回合数据](metrics/episodes.csv) · [汇总](metrics/summary.json) · "
              "[配置](config.yaml) · [输入来源](metadata.json) · [轨迹](metrics/rollouts.npz)"]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run
    summary = json.loads((out / "metrics/summary.json").read_text())
    rows = read_rows(out / "metrics/episodes.csv")
    meta = json.loads((out / "metadata.json").read_text())
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    plot_report(summary, rows, out)
    write_report(out, summary, rows, meta, cfg)


if __name__ == "__main__":
    main()
