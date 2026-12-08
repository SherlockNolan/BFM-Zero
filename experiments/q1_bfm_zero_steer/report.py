"""Summarize paired Q1 steering reward and scheduler evaluations."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def load(directory, name):
    return json.loads((directory / name).read_text())


def fmt(value, digits=3, suffix=""):
    return "—" if value is None else f"{float(value):.{digits}f}{suffix}"


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def code(name):
    return f"`{name}`"


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def rank_order(payload):
    scores = payload["scores"]
    ranking = payload.get("ranking", [])
    if isinstance(ranking, list) and all(isinstance(name, str) and name in scores for name in ranking):
        return [*ranking, *(name for name in scores if name not in ranking)]
    return sorted(
        scores, key=lambda name: scores[name].get("selection_loss", scores[name].get("loss", float("inf")))
    )


def metric_cells(metrics):
    return [
        f'{metrics["fall_episodes"]}/{metrics["episodes"]}',
        fmt(metrics["mean_speed_m_s"]),
        fmt(metrics["speed_mae_m_s"]),
        fmt(metrics["velocity_rmse_m_s"]),
        fmt(metrics["progress_m_s"]),
        percent(metrics["stall_fraction"]),
        fmt(metrics["direction_mae_deg"], 1, "°"),
        percent(metrics["direction_coverage"]),
    ]


def score_table(payload, segment=None):
    rows = []
    for name in rank_order(payload):
        entry = payload["scores"][name]
        metrics = entry if segment is None else entry.get(segment)
        if metrics is None:
            continue
        rows.append([code(name), fmt(metrics.get("loss")), *metric_cells(metrics)])
    if not rows:
        return []
    return table(
        [
            "方案", "平均片段损失", "跌倒/回合", "实速 m/s", "速度 MAE m/s", "二维速度 RMSE m/s",
            "沿目标推进 m/s", "低推进占比", "方向 MAE", "方向统计覆盖率",
        ],
        rows,
    )


def seeds_line(label, data, keys):
    for key in keys:
        seeds = data.get(key)
        if seeds is not None:
            values = ", ".join(map(str, seeds))
            return f"- {label}使用 reset seeds {values}。"
    return None


def combined_table(payload):
    rows = []
    for name in rank_order(payload):
        score = payload["scores"][name]
        fixed, changed = score["static"], score["changes"]
        rows.append([
            code(name), fmt(score["selection_loss"]), fmt(fixed["loss"]), fmt(changed["loss"]),
            f'{fixed["fall_episodes"]}/{fixed["episodes"]}',
            f'{changed["fall_episodes"]}/{changed["episodes"]}',
        ])
    return table(["方案", "综合损失", "固定损失", "变指令损失", "固定跌倒/回合", "变指令跌倒/回合"], rows)


def by_speed_table(paths, prefix):
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            trials = list(csv.DictReader(stream))
        for target in sorted({float(row["target_speed_m_s"]) for row in trials}):
            case = [row for row in trials if float(row["target_speed_m_s"]) == target]
            angles = [float(row["direction_mae_deg"]) for row in case if row.get("direction_mae_deg")]
            rows.append([
                code(path.stem.removeprefix(prefix)), f"{target:g}",
                fmt(mean(float(row["mean_speed_m_s"]) for row in case)),
                fmt(mean(float(row["velocity_rmse_m_s"]) for row in case)),
                fmt(mean(float(row["progress_m_s"]) for row in case)),
                fmt(mean(angles) if angles else None, 1, "°"),
                f'{sum(int(row["fell"]) for row in case)}/{len(case)}',
            ])
    return table(["方案", "目标 m/s", "实速 m/s", "二维速度 RMSE m/s", "沿目标推进 m/s", "方向 MAE", "跌倒/回合"], rows)


def selected_setup(directory, winner):
    file = directory / f"{winner}_schedule.json"
    if not file.is_file():
        return []
    spec = json.loads(file.read_text())
    lines = ["## 入选调度", ""]
    if spec["acceleration"] is None:
        lines += ["对速度和相对朝向在 latent 表内插值。每个控制步使用当前骨盆朝向换算世界系指令。", ""]
    else:
        lines += [
            f"速度指令变化率限制为 **{spec['acceleration']:g} m/s²**，方向变化率限制为 "
            f"**{spec['bearing_rate']:g}°/s**。latent 使用 **{spec['latent_tau']:g} s** 时间常数做滤波，"
            f"并恢复到范数 16。速度反馈增益为 **{spec['feedback_gain']:g}**。停止指令直接选择站立 latent。",
            "",
        ]
    lines += [
        f"该表覆盖至 **{spec['maximum_prompt_m_s']:g} m/s**。"
        "这表示表的命令上限，实际跟踪能力见留出集与高速压力测试。",
        "",
    ]
    mapping = spec.get("mapping")
    if mapping is None and winner == "calibrated_feedback":
        source = directory / "calibrated_mix_schedule.json"
        if source.is_file():
            mapping = json.loads(source.read_text()).get("mapping")
    if mapping:
        lines += table(
            ["目标速度 m/s", "来源奖励", "来源指令 m/s"],
            [[f'{row["target_m_s"]:g}', code(row["reward"]), f'{row["prompt_m_s"]:g}'] for row in mapping],
        )
    elif winner == "hybrid_smooth":
        lines += [
            "0.85 m/s 以下用 Tutorial 表，1.4 m/s 以上用 Vector 表。中间按速度线性混合两张 "
            "latent 表并投影回范数 16。",
            "",
        ]
    else:
        reward_name = winner.removesuffix("_smooth")
        lines += [f"latent 表来自 **{code(reward_name)}** 奖励。", ""]
    latent_file = directory / f"{winner}_latent.npz"
    lines += [f"[调度配置]({file.name}) · [latent 表]({latent_file.name})", ""]
    return lines


def reward_notes():
    return [
        "新增奖励共同使用按投影速度计算的推进门，目标非零时权重为 "
        "`clip(v∥ / max(0.11, 0.45 × 目标速度), 0, 1)`。静止和反向样本在行进指令下权重为零。",
        "",
        *table(
            ["奖励", "回放评分"],
            [
                [code("tutorial"), "原始 Tutorial 的站姿、速度和角度项"],
                [code("vector"), "SMP 风格二维速度误差与站姿项"],
                [code("tutorial_progress"), "Tutorial × 推进门"],
                [code("progress_broad"), "站姿 × 推进门 × 纵向与侧向误差高斯核，尺度分别为 "
                 "max(0.28, 0.32s) 和 max(0.20, 0.26s)"],
                [code("progress_tight"), "同上，尺度收紧为 max(0.16, 0.21s) 和 max(0.12, 0.17s)"],
                [code("speed_heading"), "站姿 × 推进门 × 速度模长误差高斯核 × 正方向余弦四次方，"
                 "速度尺度 max(0.19, 0.24s)"],
                [code("progress_gait"), "Progress Broad × (0.65 + 0.35 × 单步运动学步态项)。"
                 "步态项检查双髋屈伸反相、躯干滚转和俯仰角速度、骨盆高度"],
            ],
        ),
        "表中的 s 为目标速度，速度尺度以 m/s 计。真实 SMP 模型另对连续轨迹做风格评分。",
        "",
    ]


def style_table(style):
    scores = style.get("scores")
    if not scores:
        return []
    rows = []
    for name in rank_order(style):
        result = scores[name]
        fixed, changes = result["splits"]["static"], result["splits"]["changes"]
        rows.append([
            code(name), fmt(result["tracking_loss"]), fmt(result["style_score"]),
            percent(fixed["window_coverage"]), percent(changes["window_coverage"]),
            fmt(result["selection_loss"]), "是" if result["eligible"] else "否",
        ])
    return table(
        ["方案", "纯跟踪损失", "SMP 风格分", "固定窗口覆盖", "变指令窗口覆盖", "加风格后损失", "符合资格"],
        rows,
    )


def render(directory):
    screen = load(directory, "screen.json")
    development = load(directory, "development.json")
    holdout = load(directory, "holdout.json")
    winner = holdout["winner"]
    best_reward = rank_order(screen)[0]
    style_path = directory / "style.json"
    style = load(directory, "style.json") if style_path.is_file() else {}
    chosen_test = holdout["scores"][winner]
    updates = (screen.get("checkpoint") or {}).get("learner_updates")
    checkpoint = f"冻结的 Q1 BFM-Zero actor（{updates:,} 次 learner 更新）" if updates else "冻结的 Q1 BFM-Zero actor"
    run_device = screen.get("gpu")
    device = f"GPU {run_device}" if run_device is not None else screen.get("inference_provider", "原推理配置")
    lines = [
        "# Q1 BFM-Zero steer 奖励与调度筛选",
        "",
        f"奖励初筛中，**{code(best_reward)}** 的独立奖励损失最低。"
        f"留出集复核的入选组合为 **{code(winner)}**。",
        "",
        f"该组合在固定命令和变指令下的留出集二维速度 RMSE 分别为 "
        f"**{fmt(chosen_test['static']['velocity_rmse_m_s'])} m/s** 和 "
        f"**{fmt(chosen_test['changes']['velocity_rmse_m_s'])} m/s**。",
        "",
        f"各方案使用同一个{checkpoint}，在平地 MuJoCo 上用 {device} 推理。"
        "候选奖励用于回放状态加权和 latent 推断，"
        "调度器用于根据命令和当前状态选择或过渡 latent。",
        "",
    ]
    seeds = [
        seeds_line("奖励筛选", screen, ("calibration_seeds", "seeds")),
        seeds_line("组合筛选", development, ("development_seeds", "calibration_seeds", "seeds")),
        seeds_line("留出集", holdout, ("holdout_seeds", "seeds")),
    ]
    if any(seeds):
        lines += [*(line for line in seeds if line), ""]
    lines += [
        "每个指令片段的损失为 **二维速度 RMSE ÷ (0.4 + 目标速度) + 0.35 × 低推进占比 "
        "+ 0.9 × 跌倒指示**。低推进指沿目标方向速度低于指令的一半。综合损失按固定指令 "
        "**55%**、变指令 **45%** 加权，越低越好。",
        "",
        "固定指令每回合 5 s，跳过头 1.5 s。变指令按片段跳过头 0.4 s，使用原始指令计算误差。"
        "跌倒后速度计为零，损失包含发生跌倒的片段及后续片段。表中跌倒次数每个回合最多计一次。"
        "只有未跌倒且速度达到 max(0.10 m/s, 25% × 目标速度) 的移动帧参与方向 MAE，结合覆盖率解读。",
        "",
        "## 留出集",
        "",
        *combined_table(holdout),
        "### 固定指令",
        "",
        *score_table(holdout, "static"),
        "### 变速和变向指令",
        "",
        *score_table(holdout, "changes"),
    ]
    selected_static = directory / f"held_out_static_{winner}.csv"
    if selected_static.is_file():
        lines += [
            "### 入选组合分速度结果",
            "",
            *by_speed_table([selected_static], "held_out_static_"),
        ]
    lines += [
        "## 开发集组合筛选",
        "",
        *combined_table(development),
        "### 固定指令",
        "",
        *score_table(development, "static"),
        "### 变速和变向指令",
        "",
        *score_table(development, "changes"),
        "## 奖励初筛",
        "",
        *score_table(screen),
        *reward_notes(),
        *selected_setup(directory, winner),
    ]
    if style:
        tracking_winner = style.get("tracking_winner")
        style_winner = style.get("winner")
        lines += [
            "## SMP 动作风格",
            "",
            "使用冻结的 Q1 SMP 扩散先验评分。风格分使用开发集每条命令的第一个 reset seed，"
            "资格门槛使用全部开发集 seeds。",
            "",
            "动作风格取 10 帧连续窗口。每一帧都未跌倒、沿目标推进达到目标速度的 50%，"
            "且二维速度误差不超过 0.15 m/s + 0.5 × 目标速度时，该窗口才累积风格分。"
            "分母包含全部有效行进指令窗口，停滞、误差过大和跌倒都会压低风格分。",
            "",
        ]
        if tracking_winner and style_winner:
            lines += [
                f"开发集纯跟踪最低损失方案为 **{code(tracking_winner)}**，加入风格筛选后选中 "
                f"**{code(style_winner)}**。",
                "",
                "加入风格分的候选需满足跟踪损失在最低值的 5% 内，且跌倒回合数至多与最低损失方案相同、"
                "低推进占比最多高出 3 个百分点。最终排序损失为 **纯跟踪损失 + 0.10 × (1 − 风格分)**。",
                "",
            ]
        lines += [*style_table(style), "[SMP 评分数据](style.json)", ""]
    stress = sorted(directory.glob("stress_*.csv"))
    if stress:
        lines += [
            "## 高速压力测试",
            "",
            "用 3、4、5 m/s 正前方指令检查外推。跟踪上限按实测速、沿目标推进与跌倒判断。",
            "",
            *by_speed_table(stress, "stress_"),
            *(f"- [{file.stem}]({file.name})" for file in stress),
            "",
        ]
    lines += [
        "[奖励筛选数据](screen.json) · [开发集组合数据](development.json) · [独立留出集数据](holdout.json)",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = args.directory / "report.md"
    report.write_text(render(args.directory))
    print(report)


if __name__ == "__main__":
    main()
