"""Select Q1 steering rewards and feedback on aligned forward commands."""

import argparse
import json
import os
import time
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor

from . import evaluate as base
from .face_control import TurnLatents, YAW_RATES
from .face_evaluate import FACE_TOLERANCE, TRAVEL_TOLERANCE, Segment, Trial, rollout, save_rows, segment_rows, summarize
from .forward_alignment import ALIGNMENT_GOVERNORS, govern_aligned_speed
from .forward_reward import FORWARD_REWARD_CANDIDATES, infer_forward_turn_tables
from .forward_scheduler import ForwardController
from .reward import unit_direction
from .scheduler import angle_delta
from .study import read_schedule, write_json


DEV_SEEDS = (74521, 74522, 74523)
PACE_SEEDS = (76211, 76212, 76213)
TEST_SEEDS = (79919, 79920, 79921, 79922)
ALIGN_SPEEDS = (0.35, 0.7, 1.05, 1.4, 1.75, 2.0, 2.25)
STRESS_SPEEDS = (2.5, 3.0, 4.0, 5.0)
PACE_PROMPTS = (0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5)
GROUP_WEIGHTS = {"fixed": 0.55, "dynamic": 0.45}
HOLD_SECONDS = 0.2


@dataclass(frozen=True)
class Candidate:
    reward: str
    scheduler: str
    pace: tuple[float, ...] | None = None
    governor: str | None = None
    stationary_original: bool = False

    def controller(self, schedule, table, dt, mode, *, stationary_table=None):
        controller = ForwardController(
            schedule, table, dt, mode=mode, stationary_table=stationary_table if self.stationary_original else None,
        )
        if self.pace is None and self.governor is None:
            return controller
        lookup_speed = (0.0, *ALIGN_SPEEDS, 2.5)
        prompt_speed = (0.0, *self.pace, 2.5) if self.pace else lookup_speed
        governor = self.governor

        class PaceController:
            def latent(self, speed, target_dir, face_dir, yaw, pelvis_velocity_xy, **kwargs):
                if governor is not None:
                    speed = govern_aligned_speed(speed, target_dir, face_dir, yaw, **ALIGNMENT_GOVERNORS[governor])
                if speed <= 2.5 and abs(angle_delta(face_dir, target_dir)) <= 45:
                    speed = float(np.interp(speed, lookup_speed, prompt_speed))
                return controller.latent(speed, target_dir, face_dir, yaw, pelvis_velocity_xy, **kwargs)

        return PaceController()


def command_cases(seeds, holdout):
    bearings = (-75, 0, 75) if holdout else (-60, 0, 60)
    fixed = [
        Trial("fixed", seed, (Segment(5, speed, angle, angle),))
        for speed, angle, seed in product(ALIGN_SPEEDS, bearings, seeds)
    ]
    profiles = dict(
        speed_ramp=((1., 0., 0), (3.5, .7, 0), (6., 1.75, 0), (8.5, 0., 0)),
        brake_restart=((2.5, 1.4, 0), (4.5, 0., 0), (7.5, 1.05, 0)),
        turn_left=((2.5, .7, 0), (5., .7, 90), (7.5, 1.4, 45)),
        turn_right=((2.5, 1.4, 0), (5., 1.4, -75), (7.5, .7, -135)),
    )
    cases = fixed + [
        Trial(name, seed, tuple(Segment(t, speed, angle, angle) for t, speed, angle in profile))
        for (name, profile), seed in product(profiles.items(), seeds)
    ]
    if holdout:
        cases.extend(
            Trial("stress", seed, (Segment(5, speed, 0, 0),))
            for speed, seed in product(STRESS_SPEEDS, seeds)
        )
        cases.extend(
            Trial("hard", seed, (Segment(5, speed, 0, face),))
            for speed, face, seed in product((.7, 1.4, 2.), (-90, 90, 180), seeds)
        )
        cases.extend(Trial("zero", seed, (Segment(5, 0, 0, face),))
                     for face, seed in product((-90, 90, 180), seeds))
    return cases


def response_rows(case, trace, name, episode, dt):
    origin, velocity, yaw, fall = trace
    start = 0
    frames = round(HOLD_SECONDS / dt)
    for segment, row in zip(case.segments, segment_rows(case, trace, name, episode, dt), strict=True):
        end = round(segment.seconds / dt)
        v = velocity[start:end]
        speed = segment.speed
        actual = np.linalg.norm(v, axis=1)
        req_dir = unit_direction(segment.target_dir + origin)
        angle_error = np.rad2deg(np.arccos(np.clip(v @ req_dir / np.maximum(actual, 1e-8), -1, 1)))
        face_error = np.abs(angle_delta(segment.face_dir + origin, yaw[start:end]))
        moving_ok = (actual >= max(.1, .25 * speed)) & (angle_error <= TRAVEL_TOLERANCE)
        good = (~fall[start:end] & (face_error <= FACE_TOLERANCE)
                & (np.abs(actual - speed) <= max(.20, .25 * speed)) & (moving_ok if speed else True))
        settled = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(good, frames).all(axis=1))
        response = float(settled[0] * dt) if settled.size else None
        horizon = (end - start) * dt
        group = case.scenario if case.scenario in ("fixed", "stress", "hard", "zero") else "dynamic"
        yield dict(
            row, group=group, response_s=response, response_scored=1, response_horizon_s=horizon,
            response_capped_s=horizon if response is None else response,
            speed_overshoot_m_s=float(np.maximum(actual - speed, 0).max()),
        )
        start = end


def stats(rows):
    data = summarize(rows)
    responses = [r["response_s"] for r in rows if r["response_s"] is not None]
    for key in ("mean_speed_m_s", "progress_m_s", "response_capped_s", "speed_overshoot_m_s", "stall_fraction"):
        data[key] = float(np.mean([row[key] for row in rows]))
    data["response_s"] = float(np.mean(responses)) if responses else None
    data["response_rate"] = len(responses) / len(rows)
    data["cost"] = float(np.mean([
        1 - row["joint_tracking_fraction"] + .35 * row["velocity_rmse_m_s"] / (.4 + row["target_speed_m_s"])
        + .25 * row["response_capped_s"] / row["response_horizon_s"] for row in rows
    ]) + 2 * (1 - data["survived"]))
    return data


def grouped_stats(rows):
    return {name: stats([r for r in rows if r["group"] == name]) for name in dict.fromkeys(r["group"] for r in rows)}


def evaluate_candidate(context, name, candidate, cases, stage):
    args, cfg, model, control, actor, schedule, turns = context
    rows = []
    for offset in range(0, len(cases), args.batch_size):
        batch = cases[offset:offset + args.batch_size]
        factory = partial(candidate.controller, stationary_table=turns.get("original"))
        traces = rollout(model, control, actor, schedule, turns[candidate.reward], candidate.scheduler, batch, cfg,
                         controller_factory=factory)
        for i, (case, trace) in enumerate(zip(batch, traces, strict=True)):
            rows.extend(response_rows(case, trace, name, offset + i, cfg["control_dt"]))
    groups = grouped_stats(rows)
    score = sum(groups[group]["cost"] * weight for group, weight in GROUP_WEIGHTS.items())
    save_rows(args.output / "metrics" / f"{stage}_{name}.csv", rows)
    print(f"{stage}/{name} loss={score:.4f} fixed_joint={groups['fixed']['joint_tracking_fraction']:.1%} "
          f"dynamic_joint={groups['dynamic']['joint_tracking_fraction']:.1%}", flush=True)
    return dict(score=score, groups=groups, reward=candidate.reward, scheduler=candidate.scheduler,
                pace=candidate.pace, governor=candidate.governor, stationary_original=candidate.stationary_original)


def calibrate(context, candidate):
    args, cfg, model, control, actor, schedule, turns = context
    cases = [
        Trial("fixed", seed, (Segment(5, pace, angle, angle),))
        for pace, angle, seed in product(PACE_PROMPTS, (0, 55), PACE_SEEDS)
    ]
    traces = []
    for offset in range(0, len(cases), args.batch_size):
        traces.extend(rollout(
            model, control, actor, schedule, turns[candidate.reward], candidate.scheduler,
            cases[offset:offset + args.batch_size], cfg, controller_factory=candidate.controller,
        ))
    costs = []
    for speed in ALIGN_SPEEDS:
        by_pace = {pace: [] for pace in PACE_PROMPTS}
        for case, trace in zip(cases, traces, strict=True):
            p = case.segments[0]
            rescored = Trial(case.scenario, case.seed, (Segment(p.seconds, speed, p.target_dir, p.face_dir),))
            by_pace[p.speed].extend(response_rows(rescored, trace, "pace", 0, cfg["control_dt"]))
        costs.append([
            np.mean([1 - r["joint_tracking_fraction"] + .35 * r["velocity_rmse_m_s"] / (.4 + speed)
                     + .25 * r["response_capped_s"] / r["response_horizon_s"] + 2 * (1 - r["survived"])
                     for r in by_pace[pace]]) + .12 * abs(speed - pace)
            for pace in PACE_PROMPTS
        ])
    # Enforce monotone prompts across the independently requested speeds.
    accum = np.asarray(costs)
    parent = np.zeros(accum.shape, dtype=int)
    for i in range(1, len(ALIGN_SPEEDS)):
        for j in range(len(PACE_PROMPTS)):
            best = int(np.argmin(accum[i - 1, :j + 1]))
            accum[i, j] += accum[i - 1, best]
            parent[i, j] = best
    j = int(accum[-1].argmin())
    chosen = []
    for i in reversed(range(len(ALIGN_SPEEDS))):
        chosen.append(PACE_PROMPTS[j])
        j = parent[i, j]
    return tuple(reversed(chosen))


def setup(args):
    cfg = yaml.safe_load(base.CONFIG.read_text())
    control = yaml.safe_load((args.export / "deploy_policy.yaml").read_text())
    source = json.loads((args.export / "manifest.json").read_text())
    published = json.loads((args.schedule_directory / "manifest.json").read_text())
    if published["actor_sha256"] != source["sha256"]["actor.onnx"]:
        raise ValueError("The baseline table and actor must be from the same export")
    for directory, hashes, names in (
        (args.export, source["sha256"], ("actor.onnx", "deploy_policy.yaml", "successor_states.npz")),
        (args.schedule_directory, published["sha256"], ("calibrated_mix_latent.npz", "calibrated_mix_schedule.json")),
    ):
        for name in names:
            if base.sha256(directory / name) != hashes[name]:
                raise ValueError(f"Asset SHA-256 mismatch: {name}")
    if base.sha256(args.scene) != published["scene_sha256"]:
        raise ValueError("Use the same Q1 scene as the published steering baseline")
    schedule = read_schedule(args.schedule_directory, "calibrated_mix")
    model = base.load_model(args.scene, control, cfg)
    actor = Actor(args.export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    print(f"Using {actor.session.get_providers()[0]}", flush=True)
    return cfg, model, control, actor, schedule, source, published


def refine(args):
    start = time.monotonic()
    summary_file = args.output / "metrics/summary.json"
    summary = json.loads(summary_file.read_text())
    phase = "standstill" if args.restore_stand else "refinement"
    if phase in summary["selection"]:
        raise ValueError(f"This study already contains {phase} evaluations")
    cfg, model, control, actor, schedule, source, published = setup(args)
    metadata = json.loads((args.output / "metadata.json").read_text())
    if (metadata["actor_sha256"], metadata["scene_sha256"]) != (published["actor_sha256"], published["scene_sha256"]):
        raise ValueError("Governor refinement needs the same actor and scene as the main study")
    if metadata["replay_sha256"] != source["sha256"]["successor_states.npz"]:
        raise ValueError("Governor refinement needs the same replay as the main study")
    name = summary["winner"]
    entry = summary["holdout"][name]
    initial = Candidate(entry["reward"], entry["scheduler"], entry["pace"], entry.get("governor"))
    with np.load(args.output / "latent_tables.npz", allow_pickle=False) as bank:
        turns = {
            key: TurnLatents(bank["original_speeds_m_s" if key == "original" else "speeds_m_s"], bank[key])
            for key in dict.fromkeys(["original", initial.reward])
        }
    context = args, cfg, model, control, actor, schedule, turns
    dev = command_cases(DEV_SEEDS, False)
    if args.restore_stand:
        for seed, face in product(DEV_SEEDS, (-90, 90, 180)):
            dev.append(Trial("zero", seed, (Segment(5, 0, 0, face),)))
        options = {"zero_reference": initial, "zero_hybrid": replace(initial, stationary_original=True)}
    else:
        options = {f"align_{key}": replace(initial, governor=key) for key in ALIGNMENT_GOVERNORS}
    result = {label: evaluate_candidate(context, label, candidate, dev, phase)
              for label, candidate in options.items()}
    summary["selection"][phase] = result
    if args.restore_stand:
        winner = "zero_hybrid"
        reference = result["zero_reference"]
        improved = (result[winner]["groups"]["zero"]["joint_tracking_fraction"]
                    > reference["groups"]["zero"]["joint_tracking_fraction"]
                    and result[winner]["score"] <= reference["score"] + .02)
    else:
        winner = min(result, key=lambda label: result[label]["score"])
        reference = next(group[name] for earlier, group in summary["selection"].items()
                         if earlier != phase and name in group)
        improved = result[winner]["score"] < reference["score"]
    choice = result[winner]
    if (improved
            and choice["groups"]["fixed"]["joint_tracking_fraction"]
            >= reference["groups"]["fixed"]["joint_tracking_fraction"] - .02
            and choice["groups"]["dynamic"]["survived"] >= reference["groups"]["dynamic"]["survived"]):
        summary["holdout"][winner] = evaluate_candidate(
            context, winner, options[winner], command_cases(TEST_SEEDS, True), "holdout",
        )
        summary["winner"] = winner
    print(f"After {phase} ablation: {summary['winner']}", flush=True)
    summary["elapsed_s"] += time.monotonic() - start
    metadata["alignment_governors"] = ALIGNMENT_GOVERNORS
    write_json(args.output / "metadata.json", metadata)
    write_json(summary_file, summary)


def launch(args):
    start = time.monotonic()
    (args.output / "metrics").mkdir(parents=True, exist_ok=True)
    cfg, model, control, actor, schedule, source, published = setup(args)
    replay = args.export / "successor_states.npz"
    old_speeds = schedule.table.speeds
    speeds = np.r_[old_speeds, [3., 4., 5.]]
    infer_args = (replay, speeds, schedule.table.angle_step_deg, cfg["standing_height_m"], cfg["latent_temperature"])
    banks, support = infer_forward_turn_tables(*infer_args)
    torso, _ = base.replay_states(model, args.export)
    torso_bank, torso_support = infer_forward_turn_tables(*infer_args, variants=("product",), velocity_xy=torso.velocity_xy)
    banks["torso_product"] = torso_bank["product"]
    banks["original"] = banks["product"][:, :len(old_speeds)].copy()
    turns = {name: TurnLatents(old_speeds if name == "original" else speeds, bank) for name, bank in banks.items()}
    np.savez_compressed(args.output / "latent_tables.npz", speeds_m_s=speeds, original_speeds_m_s=old_speeds,
                        yaw_rates_rad_s=YAW_RATES, **banks)
    write_json(args.output / "metrics/replay_support.json", {"pelvis": support, "torso": torso_support})
    write_json(args.output / "metadata.json", {
        "source_export": str(args.export.resolve()), "schedule_directory": str(args.schedule_directory.resolve()),
        "scene": str(args.scene.resolve()), "scene_sha256": published["scene_sha256"],
        "actor_sha256": published["actor_sha256"], "replay_sha256": source["sha256"]["successor_states.npz"],
        "train_status": source["train_status"], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "provider": actor.session.get_providers()[0], "development_seeds": DEV_SEEDS, "holdout_seeds": TEST_SEEDS,
        "pace_seeds": PACE_SEEDS, "selection_weights": GROUP_WEIGHTS, "response_hold_s": HOLD_SECONDS,
        "aligned_speeds_m_s": ALIGN_SPEEDS, "stress_speeds_m_s": STRESS_SPEEDS, "simulation": cfg,
    })
    context = args, cfg, model, control, actor, schedule, turns
    baseline = Candidate("original", "turn_delta")
    travel = Candidate("original", "calibrated_mix")
    dev = command_cases(DEV_SEEDS, False)
    selection = {}
    candidates = {"baseline": baseline, "travel_only": travel}
    candidates.update({f"reward_{name}": Candidate(name, "joint_rate")
                       for name in (*FORWARD_REWARD_CANDIDATES, "torso_product")})
    selection["reward"] = {
        name: evaluate_candidate(context, name, candidate, dev, "reward") for name, candidate in candidates.items()
    }
    joint_name = min((name for name in candidates if name.startswith("reward_")),
                     key=lambda name: selection["reward"][name]["score"])
    best_reward = candidates[joint_name].reward
    write_json(args.output / "metrics/development.json", selection)
    print(f"Fixed joint scheduler reward winner: {best_reward}", flush=True)
    combinations = {
        f"schedule_{mode}": Candidate(best_reward, mode)
        for mode in ("turn_delta", "single_ema", "vector_limit", "vector_feedback", "yaw_damped")
    }
    combinations["schedule_product_single_ema"] = Candidate("product", "single_ema")
    candidates.update(combinations)
    selection["scheduler"] = {
        name: evaluate_candidate(context, name, candidate, dev, "scheduler") for name, candidate in combinations.items()
    }
    development = selection["reward"] | selection["scheduler"]
    # The travel-only reference does not receive a face command.
    previous = min((name for name in development if name != "travel_only"),
                   key=lambda name: development[name]["score"])
    initial = candidates[previous]
    print(f"Before pace calibration: {previous}", flush=True)
    pace = calibrate(context, initial)
    print(f"Monotone pace prompts: {pace}", flush=True)
    candidates["pace_calibrated"] = Candidate(initial.reward, initial.scheduler, pace)
    selection["calibration"] = {
        "pace_calibrated": evaluate_candidate(context, "pace_calibrated", candidates["pace_calibrated"], dev, "calibration")
    }
    all_scores = development | selection["calibration"]
    winner = min((previous, "pace_calibrated"), key=lambda name: all_scores[name]["score"])
    write_json(args.output / "metrics/development.json", selection)
    print(f"Selected on aligned development cases: {winner}", flush=True)
    cases = command_cases(TEST_SEEDS, True)
    holdout = {
        name: evaluate_candidate(context, name, candidates[name], cases, "holdout")
        for name in dict.fromkeys(("baseline", "travel_only", winner))
    }
    write_json(args.output / "metrics/summary.json", dict(
        winner=winner, selection=selection, holdout=holdout, elapsed_s=time.monotonic() - start,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=96)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--refine", action="store_true", help="Run the yaw-alignment speed governor ablation")
    phases.add_argument("--restore-stand", action="store_true", help="Compare original stand-and-turn recovery")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    (refine if args.refine or args.restore_stand else launch)(args)


if __name__ == "__main__":
    main()
