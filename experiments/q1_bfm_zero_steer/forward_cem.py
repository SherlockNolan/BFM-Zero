"""Probe sustainable aligned speed with bounded CEM over frozen Q1 latents."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor

from . import evaluate as base
from .face_control import TurnLatents, YAW_RATES, infer_turn_tables
from .face_evaluate import Segment, Trial, rollout, save_rows
from .forward_study import Candidate, response_rows, stats
from .reward import project_z, unit_direction
from .study import read_schedule, write_json


DEV_SEEDS = (91313, 91314)
TEST_SEEDS = (91325, 91326, 91327, 91328)
WARMUP_S = 1.5
START_RAMP_S = 0.75
SEARCH_RADIUS = 8.0
SEARCH_DIM = 16


class DirectController:
    """Ramp from stand to a fixed forward latent without a speed lookup."""

    def __init__(self, stand, target, dt):
        self.stand = stand
        self.target = target
        self.ramp_step = dt / START_RAMP_S
        self.fraction = 0.0

    def latent(self, speed, target_dir, face_dir, yaw, pelvis_velocity_xy):
        self.fraction = min(1.0, self.fraction + self.ramp_step)
        if self.fraction == 1.0:
            return self.target
        return project_z((1 - self.fraction) * self.stand + self.fraction * self.target)


def evaluate(context, speed, seeds, duration, name, prompts=None, candidate=None):
    model, control, actor, cfg, schedule, turns, batch_size = context
    options = [None] if prompts is None else prompts
    jobs = list(product(range(len(options)), seeds))
    dt = cfg["control_dt"]
    measure_start = round(WARMUP_S / dt)
    window_frames = round(1.0 / dt)
    rows = [[] for _ in options]
    stand = schedule.table.latent(0, 0)
    for offset in range(0, len(jobs), batch_size):
        batch = jobs[offset:offset + batch_size]
        cases = [Trial("stress", seed, (Segment(duration, speed, 0, 0),)) for _, seed in batch]
        if prompts is None:
            traces = rollout(
                model, control, actor, schedule, turns[candidate.reward], candidate.scheduler, cases, cfg,
                controller_factory=candidate.controller,
            )
        else:
            targets = iter(options[index] for index, _ in batch)

            def factory(schedule, turn_latents, dt, mode):
                return DirectController(stand, next(targets), dt)

            traces = rollout(model, control, actor, schedule, None, "fixed_prompt", cases, cfg,
                             controller_factory=factory)
        for i, ((index, _), case, trace) in enumerate(zip(batch, cases, traces, strict=True)):
            origin, velocity, yaw, fall = trace
            row, = response_rows(case, trace, name, offset + i, dt)
            v = velocity[measure_start:]
            direction = unit_direction(origin)
            progress = v @ direction
            face = np.abs((yaw[measure_start:] - origin + 180) % 360 - 180)
            travel_ok = progress >= np.cos(np.deg2rad(25)) * np.maximum(np.linalg.norm(v, axis=1), 0.1)
            valid = ~fall[measure_start:]
            window = np.lib.stride_tricks.sliding_window_view
            aligned = window(valid, window_frames).all(axis=1) & (
                window((face <= 30) & travel_ok, window_frames).mean(axis=1) >= 0.8
            )
            aligned_windows = window(progress, window_frames).mean(axis=1)[aligned]
            row["along_q25_m_s"] = float(np.quantile(progress, 0.25))
            row["face_mae_with_fall_deg"] = float(np.where(valid, face, 180).mean())
            row["best_aligned_1s_along_m_s"] = float(aligned_windows.max()) if len(aligned_windows) else None
            rows[index].append(row)
    return rows


def rank(rows):
    speed = rows[0]["target_speed_m_s"]
    return sum(not row["survived"] for row in rows), float(np.mean([
        row["velocity_rmse_m_s"] / speed + .45 * row["face_mae_with_fall_deg"] / 90
        + .25 * (1 - np.clip(row["along_q25_m_s"] / speed, -1, 1)) for row in rows
    ]))


def warm_starts(schedule, banks, speed):
    table = schedule.table
    anchors = [table.latent(min(pace, table.speeds[-1]), 0) for pace in (1.6, 1.8, 2, 2.25, 2.5)]
    for name, bank in banks.items():
        if name == "original":
            continue
        zero_rate = bank.zero_rate
        anchors.extend(zero_rate.latent(min(pace, zero_rate.speeds[-1]), 0) for pace in (2.0, 2.5, speed))
    unique = []
    for anchor in anchors:
        if all(np.linalg.norm(anchor - existing) > 1e-4 for existing in unique):
            unique.append(anchor)
    return np.stack(unique)


def search(context, speed, anchors, budget, rounds):
    rng = np.random.default_rng(70623 + round(100 * speed))
    initial = np.linspace(0, len(anchors) - 1, min(len(anchors), budget), dtype=int)
    seeds = anchors[initial]
    histories = []
    initial_rows = evaluate(context, speed, DEV_SEEDS, 4.0, "warm_start", seeds)
    best_index = min(range(len(seeds)), key=lambda index: rank(initial_rows[index]))
    best = seeds[best_index]
    best_rows = initial_rows[best_index]
    warm_best = best.copy()
    histories.append(dict(round=0, candidates=len(seeds), falls=rank(best_rows)[0], cost=rank(best_rows)[1]))
    # Freeze a tangent basis around the best zero-shot prompt. The first
    # directions span its neighbors and the remaining directions allow local exploration.
    radial = best / np.linalg.norm(best)
    anchor_delta = anchors - best
    anchor_delta -= np.outer(anchor_delta @ radial, radial)
    _, singular, vectors = np.linalg.svd(anchor_delta, full_matrices=False)
    informative = vectors[:min(8, int(np.sum(singular >= 1e-3)))]
    random = rng.standard_normal((256, SEARCH_DIM - len(informative)))
    random -= np.outer(radial, radial @ random)
    random -= informative.T @ (informative @ random)
    basis = np.concatenate((informative.T, np.linalg.qr(random)[0]), axis=1)
    mean = np.zeros(SEARCH_DIM)
    std = np.full(SEARCH_DIM, 1.4)
    initial_best = best.copy()
    best_coeff = np.zeros_like(mean)
    for iteration in range(1, rounds):
        population = rng.normal(mean, std, size=(budget, SEARCH_DIM))
        population[0] = best_coeff
        radius = np.linalg.norm(population, axis=1, keepdims=True)
        population *= SEARCH_RADIUS / np.maximum(radius, SEARCH_RADIUS)
        latent = project_z(initial_best + population @ basis.T)
        rows = evaluate(context, speed, DEV_SEEDS, 4.0, f"cem_round_{iteration}", latent)
        order = sorted(range(budget), key=lambda index: rank(rows[index]))
        winner = order[0]
        if rank(rows[winner]) < rank(best_rows):
            best, best_rows, best_coeff = latent[winner], rows[winner], population[winner].copy()
        elite = population[order[:max(2, budget // 4)]]
        mean = .25 * mean + .75 * elite.mean(axis=0)
        std = np.maximum(.25, .25 * std + .75 * elite.std(axis=0))
        histories.append(dict(round=iteration, candidates=len(population), falls=rank(best_rows)[0], cost=rank(best_rows)[1]))
        print(f"{speed:g} m/s round {iteration + 1}/{rounds} falls={rank(best_rows)[0]} "
              f"cost={rank(best_rows)[1]:.3f}", flush=True)
    return warm_best, best, histories


def summarize(rows):
    data = stats(rows)
    aligned = [row["best_aligned_1s_along_m_s"] for row in rows if row["best_aligned_1s_along_m_s"] is not None]
    data["aligned_window_seed_rate"] = len(aligned) / len(rows)
    data["mean_best_aligned_1s_along_m_s"] = float(np.mean(aligned)) if aligned else None
    data["along_q25_m_s"] = float(np.mean([row["along_q25_m_s"] for row in rows]))
    return data


def load_banks(args, schedule, cfg, metadata):
    before = schedule.table.speeds
    if args.study is not None:
        study_metadata = json.loads((args.study / "metadata.json").read_text())
        for field in ("actor_sha256", "scene_sha256", "replay_sha256"):
            if study_metadata[field] != metadata[field]:
                raise ValueError(f"Steering study {field} differs from the selected assets")
        with np.load(args.study / "latent_tables.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["yaw_rates_rad_s"], YAW_RATES):
                raise ValueError("The study uses a different yaw-rate grid")
            speeds = archive["speeds_m_s"]
            return {
                name: TurnLatents(archive["original_speeds_m_s"] if name == "original" else speeds, archive[name])
                for name in ("original", "product", "yaw_floor_50", "yaw_floor_70", "additive_70", "torso_product")
            }
    speeds = np.unique(np.r_[before, args.speeds])
    bank = infer_turn_tables(
        args.export / "successor_states.npz", speeds, schedule.table.angle_step_deg,
        cfg["standing_height_m"], cfg["latent_temperature"],
    )
    return {
        "original": TurnLatents(before, bank[:, np.searchsorted(speeds, before)]),
        "product": TurnLatents(speeds, bank),
    }


def setup(args):
    cfg = yaml.safe_load(base.CONFIG.read_text())
    source = json.loads((args.export / "manifest.json").read_text())
    published = json.loads((args.schedule_directory / "manifest.json").read_text())
    actor_hash = source["sha256"]["actor.onnx"]
    if published["actor_sha256"] != actor_hash or published["scene_sha256"] != base.sha256(args.scene):
        raise ValueError("Compare against the actor and collision scene of the published steering baseline")
    for path, hashes, names in (
        (args.export, source["sha256"], ("actor.onnx", "deploy_policy.yaml", "successor_states.npz")),
        (args.schedule_directory, published["sha256"], ("calibrated_mix_latent.npz", "calibrated_mix_schedule.json")),
    ):
        for name in names:
            if base.sha256(path / name) != hashes[name]:
                raise ValueError(f"Asset SHA-256 mismatch: {name}")
    schedule = read_schedule(args.schedule_directory, "calibrated_mix")
    control = yaml.safe_load((args.export / "deploy_policy.yaml").read_text())
    model = base.load_model(args.scene, control, cfg)
    actor = Actor(args.export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    metadata = {
        "actor_sha256": actor_hash, "scene_sha256": published["scene_sha256"],
        "replay_sha256": source["sha256"]["successor_states.npz"], "train_status": source["train_status"],
        "export": str(args.export.resolve()), "scene": str(args.scene.resolve()),
        "schedule_directory": str(args.schedule_directory.resolve()),
        "study": str(args.study.resolve()) if args.study else None,
        "provider": actor.session.get_providers()[0], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "development_seeds": DEV_SEEDS, "holdout_seeds": TEST_SEEDS, "warmup_s": WARMUP_S,
        "start_ramp_s": START_RAMP_S, "development_horizon_s": 4., "holdout_horizon_s": 6.,
        "budget": args.candidates, "rounds": args.rounds, "search_speeds_m_s": args.search_speeds,
        "search_radius": SEARCH_RADIUS, "search_dimensions": SEARCH_DIM,
    }
    banks = load_banks(args, schedule, cfg, metadata)
    return (model, control, actor, cfg, schedule, banks, args.batch_size), metadata


def score_report(results):
    lines = [
        "# Q1 冻结 actor 的同向高速 latent 探测", "",
        "两组开发种子用于选择 latent，四组独立种子用于汇报。固定 latent 控制器在 0.75 s 内从站立"
        "逐步切换到候选 latent。每条指令的误差使用原始目标速度，评估跳过前 1.5 s。最高 1 s 速度要求"
        "窗口全程未跌倒，并有至少 80% 的帧满足身体朝向误差 ≤30°、行进角 ≤25°。", "",
        "| 目标 m/s | 方案 | 实速 m/s | 沿目标推进 m/s | 推进第 25 百分位 m/s | 朝向 MAE ° | "
        "二维速度 RMSE m/s | 存活 | 最佳对齐 1 s m/s | 有对齐窗口 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for speed, candidates in results.items():
        for name, row in candidates.items():
            face_mae = row["face_mae_deg"]
            face = f"{face_mae:.1f}" if face_mae is not None else "—"
            aligned = row["mean_best_aligned_1s_along_m_s"]
            peak = f"{aligned:.3f}" if aligned is not None else "—"
            lines.append(
                f"| {speed} | {name} | {row['mean_speed_m_s']:.3f} | {row['progress_m_s']:.3f} | "
                f"{row['along_q25_m_s']:.3f} | {face} | {row['velocity_rmse_m_s']:.3f} | "
                f"{row['surviving_episodes']}/{row['episodes']} | {peak} | {row['aligned_window_seed_rate']:.0%} |"
            )
    lines += ["", "[逐回合指标](metrics/holdout.csv) · [完整结果](metrics/summary.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--speeds", type=float, nargs="+", default=(2.5, 3.0, 4.0, 5.0))
    parser.add_argument("--search-speeds", type=float, nargs="*", default=(2.5, 3.0))
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=4, help="Number of rounds including warm-start selection")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not all(np.isfinite(speed) and speed > 0 for speed in (*args.speeds, *args.search_speeds)):
        parser.error("Speeds must be finite and positive")
    if args.candidates < 4 or args.rounds < 1 or args.batch_size < 1:
        parser.error("Expected at least four candidates, one round and a positive batch size")
    context, metadata = setup(args)
    (args.output / "metrics").mkdir(parents=True, exist_ok=True)
    write_json(args.output / "metadata.json", metadata)
    _, _, _, _, schedule, banks, _ = context
    candidates = {"turn_delta_baseline": Candidate("original", "turn_delta")}
    if args.study is not None and (args.study / "metrics/summary.json").is_file():
        study = json.loads((args.study / "metrics/summary.json").read_text())
        winner = study["holdout"][study["winner"]]
        if study["winner"] != "baseline":
            pace = tuple(winner["pace"]) if winner["pace"] is not None else None
            candidates["selected_forward"] = Candidate(winner["reward"], winner["scheduler"], pace)
    results, histories, holdout_rows, saved = {}, {}, [], {}
    for speed in dict.fromkeys(args.speeds):
        anchors = warm_starts(schedule, banks, speed)
        rounds = args.rounds if speed in args.search_speeds else 1
        warm, best, history = search(context, speed, anchors, args.candidates, rounds)
        histories[str(speed)] = history
        names = {"direct_seed": warm}
        if rounds > 1:
            names["cem"] = best
        rows = {
            name: evaluate(context, speed, TEST_SEEDS, 6.0, name, candidate=candidate)[0]
            for name, candidate in candidates.items()
        }
        for name, prompt in names.items():
            rows[name] = evaluate(context, speed, TEST_SEEDS, 6.0, name, prompts=[prompt])[0]
            saved[f"{name}_{speed:g}_m_s"] = prompt
        results[str(speed)] = {name: summarize(values) for name, values in rows.items()}
        holdout_rows.extend(row for group in rows.values() for row in group)
        print(f"{speed:g} m/s holdout: " + ", ".join(
            f"{name} along={data['progress_m_s']:.2f} survive={data['surviving_episodes']}/{data['episodes']}"
            for name, data in results[str(speed)].items()), flush=True)
        write_json(args.output / "metrics/summary.json", {"development": histories, "holdout": results})
        save_rows(args.output / "metrics/holdout.csv", holdout_rows)
        np.savez_compressed(args.output / "forward_latents.npz", **saved)
        (args.output / "report.md").write_text(score_report(results))


if __name__ == "__main__":
    main()
