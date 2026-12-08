"""Evaluate independent travel and facing commands for the frozen Q1 actor."""

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup.simulation import G1Simulation
from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor

from . import evaluate as base
from .face_control import (
    HEADING_KP, YAW_BANDWIDTH, YAW_CORRECTION_WEIGHT, YAW_RATES, FaceController, TurnLatents, infer_turn_tables,
)
from .reward import unit_direction
from .scheduler import angle_delta
from .study import metrics, read_schedule, write_json


DEV_SEEDS = (51983, 51984, 51985)
HOLDOUT_SEEDS = (67109, 67110, 67111, 67112)
DEV_BEARINGS = (-90, 0, 90, 180)
HOLDOUT_BEARINGS = (-135, -90, -45, 0, 45, 90, 135, 180)
DEV_SPEEDS = (0.7, 1.4)
HOLDOUT_SPEEDS = (0.35, 0.7, 1.4, 2.0)
BASELINE = "calibrated_mix"
FACE_MODES = ("joint_yaw_rate", "turn_delta")
SPLIT_WEIGHTS = {"fixed": 0.65, "face_change": 0.125, "travel_change": 0.125, "turn_in_place": 0.10}
FACE_TOLERANCE = 20
TRAVEL_TOLERANCE = 25
BASE_WARMUP = 1.5
CHANGE_WARMUP = 0.4


@dataclass(frozen=True)
class Segment:
    seconds: float
    speed: float
    target_dir: int
    face_dir: int


@dataclass(frozen=True)
class Trial:
    scenario: str
    seed: int
    segments: tuple[Segment, ...]


def trials(holdout):
    seeds = HOLDOUT_SEEDS if holdout else DEV_SEEDS
    bearings = HOLDOUT_BEARINGS if holdout else DEV_BEARINGS
    speeds = HOLDOUT_SPEEDS if holdout else DEV_SPEEDS
    cases = [
        Trial("fixed", seed, (Segment(5, speed, target_dir, face_dir),))
        for speed, target_dir, face_dir, seed in product(speeds, bearings, bearings, seeds)
    ]
    cases.extend(
        Trial("turn_in_place", seed, (Segment(5, 0, 0, face_dir),))
        for face_dir, seed in product(bearings, seeds)
    )
    for speed, new_bearing, seed in product(DEV_SPEEDS, (-90, 90), seeds):
        for name, move, face in [("face_change", 0, new_bearing), ("travel_change", new_bearing, 0)]:
            cases.append(Trial(name, seed, (
                Segment(2.5, speed, 0, 0), Segment(5.5, speed, move, face), Segment(8.5, speed, 0, 0),
            )))
    return cases


def baseline_cases(cases):
    unique, lookup, indices = [], {}, []
    for trial in cases:
        key = trial.seed, tuple((s.seconds, s.speed, s.target_dir) for s in trial.segments)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(trial)
        indices.append(lookup[key])
    return unique, indices


def rollout(model, control, actor, schedule, turn_latents, mode, cases, cfg, *, controller_factory=FaceController):
    dt = cfg["control_dt"]
    steps = max(round(case.segments[-1].seconds / dt) for case in cases)
    simulations = [G1Simulation(model, control, cfg) for _ in cases]
    controllers = [controller_factory(schedule, turn_latents, dt, mode) for _ in cases]
    shape = (len(cases), steps)
    speed, travel_dir, face_dir, yaw = np.zeros((4, *shape))
    velocity = np.zeros((*shape, 2))
    valid = np.zeros(shape, dtype=bool)
    fall = np.zeros(shape, dtype=bool)
    dead = np.zeros(len(cases), dtype=bool)
    down = np.zeros(len(cases), dtype=int)
    hold_steps = round(cfg["fall_hold_s"] / dt)
    for i, (simulation, case) in enumerate(zip(simulations, cases)):
        origin = np.rad2deg(base.reset(simulation, case.seed, cfg))
        start = 0
        for segment in case.segments:
            end = round(segment.seconds / dt)
            speed[i, start:end] = segment.speed
            travel_dir[i, start:end] = segment.target_dir + origin
            face_dir[i, start:end] = segment.face_dir + origin
            valid[i, start:end] = True
            start = end
    for step in range(steps):
        fall[:, step] = dead
        active = np.flatnonzero(valid[:, step] & ~dead)
        if not len(active):
            continue
        observations = []
        for i in active:
            simulation = simulations[i]
            heading = np.rad2deg(base.heading(simulation.data))
            extra = {}
            if mode == "yaw_damped":
                pelvis_axes = simulation.data.xmat[simulation.pelvis]
                rate = (pelvis_axes[7:9] @ simulation.data.qvel[4:6]) / max(
                    pelvis_axes[0] ** 2 + pelvis_axes[3] ** 2, 1e-6
                )
                extra["yaw_rate"] = rate
            latent = controllers[i].latent(
                speed[i, step], travel_dir[i, step], face_dir[i, step], heading, simulation.data.qvel[:2], **extra
            )
            observations.append(simulation.policy_input(latent))
        actions = actor(np.concatenate(observations))
        if not np.isfinite(actions).all():
            raise RuntimeError(f"Nonfinite actor output at control step {step}")
        for i, action in zip(active, actions):
            simulation = simulations[i]
            posture = simulation.step(action)
            data = simulation.data
            finite = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            low = posture.pelvis_height < cfg["fall_height_m"] or posture.torso_up < cfg["fall_torso_up"]
            down[i] = down[i] + 1 if low else 0
            dead[i] = fall[i, step] = not finite or down[i] >= hold_steps
            if not dead[i]:
                velocity[i, step] = data.qvel[:2]
                yaw[i, step] = np.rad2deg(base.heading(data))
    return [
        (travel_dir[i, 0] - case.segments[0].target_dir, velocity[i], yaw[i], fall[i])
        for i, case in enumerate(cases)
    ]


def segment_rows(case, trace, mode, episode, dt):
    origin, velocity, yaw, fall = trace
    start = 0
    for i, segment in enumerate(case.segments):
        end = round(segment.seconds / dt)
        skip = CHANGE_WARMUP if len(case.segments) > 1 else BASE_WARMUP
        window = slice(start + round(skip / dt), end)
        v = velocity[window]
        dead = fall[window]
        speed = segment.speed
        direction = unit_direction(segment.target_dir + origin)
        magnitude = np.linalg.norm(v, axis=1)
        face_error = np.abs(angle_delta(segment.face_dir + origin, yaw[window]))
        value = metrics(v, np.broadcast_to(direction, v.shape), speed, dead, fall[start:end].any())
        cosine = (v @ direction) / np.maximum(magnitude, 1e-8)
        travel_error = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        travel_ok = (magnitude >= max(0.10, 0.25 * speed)) & (travel_error <= TRAVEL_TOLERANCE)
        speed_ok = np.abs(magnitude - speed) <= max(0.20, 0.25 * speed)
        joint_ok = ~dead & speed_ok & (face_error <= FACE_TOLERANCE) & (travel_ok if speed else True)
        face_penalty = np.where(dead, 180, face_error).mean()
        offset = int(angle_delta(segment.face_dir, segment.target_dir))
        yield {
            "controller": mode, "scenario": case.scenario, "seed": case.seed, "episode": episode, "segment": i,
            "target_dir_deg": segment.target_dir, "face_dir_deg": segment.face_dir,
            "face_minus_travel_deg": 180 if offset == -180 else offset,
            "survived": int(not fall[:end].any()),
            "face_mae_deg": float(face_error[~dead].mean()) if (~dead).any() else None,
            "face_coverage": float((~dead).mean()),
            "joint_tracking_fraction": float(joint_ok.mean()),
            "dual_loss": value["loss"] + float(0.7 * face_penalty / 90),
            **value,
        }
        start = end


def run_mode(model, control, actor, schedule, turns, cases, cfg, mode, batch_size, label):
    simulations, indices = baseline_cases(cases) if mode == BASELINE else (cases, range(len(cases)))
    traces = []
    for start in range(0, len(simulations), batch_size):
        batch = simulations[start:start + batch_size]
        traces.extend(rollout(model, control, actor, schedule, turns, mode, batch, cfg))
        print(f"{label} {mode} physics rollouts {len(traces)}/{len(simulations)}", flush=True)
    rows = [
        row for i, (case, index) in enumerate(zip(cases, indices))
        for row in segment_rows(case, traces[index], mode, i, cfg["control_dt"])
    ]
    return rows, len(simulations)


MEASURES = (
    "survived", "face_mae_deg", "direction_mae_deg", "speed_mae_m_s", "velocity_rmse_m_s",
    "direction_coverage", "face_coverage", "joint_tracking_fraction", "dual_loss",
)


def summarize(rows):
    summary = {}
    for name in MEASURES:
        values = [row[name] for row in rows if row[name] is not None]
        summary[name] = float(np.mean(values)) if values else None
    final = {row["episode"]: row for row in rows}
    return dict(
        summary, survived=sum(row["survived"] for row in final.values()) / len(final),
        episodes=len(final), segments=len(rows), surviving_episodes=sum(row["survived"] for row in final.values()),
    )


def by_scenario(rows):
    return {name: summarize([row for row in rows if row["scenario"] == name]) for name in SPLIT_WEIGHTS}


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--schedule-directory", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    start = time.monotonic()
    cfg = yaml.safe_load(base.CONFIG.read_text())
    control = yaml.safe_load((args.export / "deploy_policy.yaml").read_text())
    source = json.loads((args.export / "manifest.json").read_text())
    published = json.loads((args.schedule_directory / "manifest.json").read_text())
    if published["actor_sha256"] != source["sha256"]["actor.onnx"]:
        raise ValueError("The baseline table and actor must be from the same export")
    for name in ("actor.onnx", "deploy_policy.yaml", "successor_states.npz"):
        if base.sha256(args.export / name) != source["sha256"][name]:
            raise ValueError(f"Actor export SHA-256 mismatch: {name}")
    for name in (f"{BASELINE}_latent.npz", f"{BASELINE}_schedule.json"):
        if base.sha256(args.schedule_directory / name) != published["sha256"][name]:
            raise ValueError(f"Steering schedule SHA-256 mismatch: {name}")
    scene_hash = base.sha256(args.scene)
    if scene_hash != published["scene_sha256"]:
        raise ValueError("Use the same Q1 collision scene as the published baseline")

    output = args.output
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    schedule = read_schedule(args.schedule_directory, BASELINE)
    model = base.load_model(args.scene, control, cfg)
    actor = Actor(args.export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    print(f"Actor provider {actor.session.get_providers()[0]}", flush=True)
    bank = infer_turn_tables(
        args.export / "successor_states.npz", schedule.table.speeds, schedule.table.angle_step_deg,
        cfg["standing_height_m"], cfg["latent_temperature"],
    )
    turns = TurnLatents(schedule.table.speeds, bank)
    np.savez_compressed(output / "turn_latents.npz", speeds_m_s=schedule.table.speeds,
                        yaw_rates_rad_s=YAW_RATES, angle_step_deg=schedule.table.angle_step_deg, latents=bank)
    print(f"Inferred yaw-rate latents {bank.shape}", flush=True)
    write_json(output / "metadata.json", {
        "source_export": str(args.export.resolve()), "schedule_directory": str(args.schedule_directory.resolve()),
        "actor_sha256": source["sha256"]["actor.onnx"], "replay_sha256": source["sha256"]["successor_states.npz"],
        "scene": str(args.scene.resolve()), "scene_sha256": scene_hash, "train_status": source["train_status"],
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "provider": actor.session.get_providers()[0],
        "simulation": cfg, "development_seeds": DEV_SEEDS, "holdout_seeds": HOLDOUT_SEEDS,
        "holdout_bearings_deg": HOLDOUT_BEARINGS, "holdout_speeds_m_s": HOLDOUT_SPEEDS,
        "yaw_rates_rad_s": YAW_RATES.tolist(), "heading_kp": HEADING_KP, "yaw_bandwidth_rad_s": YAW_BANDWIDTH,
        "yaw_correction_weight": YAW_CORRECTION_WEIGHT, "selection_weights": SPLIT_WEIGHTS,
        "face_tolerance_deg": FACE_TOLERANCE, "travel_tolerance_deg": TRAVEL_TOLERANCE,
        "warmup_s": BASE_WARMUP, "change_warmup_s": CHANGE_WARMUP,
        "baseline_reuses_identical_velocity_commands_across_face_labels": True,
    })
    dev, holdout = {}, {}
    development_trials = trials(False)
    for mode in (BASELINE, *FACE_MODES):
        rows, count = run_mode(model, control, actor, schedule, turns, development_trials, cfg, mode,
                               args.batch_size, "development")
        split = by_scenario(rows)
        loss = sum(weight * split[name]["dual_loss"] for name, weight in SPLIT_WEIGHTS.items())
        dev[mode] = {"loss": loss, "simulations": count, **split}
        save_rows(metrics_dir / f"development_{mode}.csv", rows)
        print(f"development {mode} selection loss {loss:.4f}", flush=True)
    winner = min(FACE_MODES, key=lambda name: dev[name]["loss"])
    write_json(metrics_dir / "development.json", {"selected_face_controller": winner, "scores": dev})
    print(f"Selected face controller {winner}", flush=True)
    holdout_trials = trials(True)
    for mode in (BASELINE, winner):
        rows, count = run_mode(model, control, actor, schedule, turns, holdout_trials, cfg, mode,
                               args.batch_size, "holdout")
        holdout[mode] = {"simulations": count, **by_scenario(rows)}
        save_rows(metrics_dir / f"holdout_{mode}.csv", rows)
    write_json(metrics_dir / "summary.json", {
        "selected_face_controller": winner, "development": dev, "holdout": holdout,
        "elapsed_s": time.monotonic() - start,
    })
    print(f"Finished in {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
