"""Relabel Q1 replay and measure zero-shot steering in MuJoCo."""

import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

from ..g1_bfm_zero_getup.simulation import G1Simulation
from ..g1_bfm_zero_getup_shaping.evaluate import Actor
from .reward import LocomotionState, SteeringLatents, locomotion_reward, standing_score, unit_direction

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("configs") / "eval.yaml"
WORLD = ROOT / "experiments/q1_bfm_zero_getup/configs/shaping.yaml"
MEAN_FIELDS = (
    "speed_m_s", "speed_mae_m_s", "signed_progress_m_s", "velocity_rmse_m_s",
    "direction_mae_deg", "direction_coverage", "net_direction_error_deg",
    "torso_speed_m_s", "torso_speed_mae_m_s", "airborne_fraction", "tutorial_return",
)


@dataclass(frozen=True)
class Command:
    group: str
    frame: str
    speed: float
    angle: float

    def world_bearing(self, yaw_rad, start_yaw_rad):
        if self.frame == "ego":
            return self.angle + np.rad2deg(yaw_rad)
        return self.angle + (np.rad2deg(start_yaw_rad) if self.group == "world_sweep" else 0.0)


def command_suite(cfg):
    paper = [(0.0, 0.0), (0.3, 0.0), (0.7, 0.0), (0.7, -90.0), (0.7, 90.0), (0.3, 180.0)]
    return (
        [Command("paper", "ego", speed, angle) for speed, angle in paper]
        + [Command("forward_sweep", "ego", speed, 0.0) for speed in cfg["forward_speeds_m_s"]]
        + [
            Command("world_sweep", "world", speed, angle)
            for speed in cfg["world_speeds_m_s"]
            for angle in cfg["world_directions_deg"]
        ]
    )


def heading(data):
    return np.arctan2(data.xmat[1, 3], data.xmat[1, 0])


def q1_scene_spec(scene):
    """Apply the self-contact setup used by the flat Q1 evaluations."""
    spec = mj.MjSpec.from_file(str(scene))
    world = yaml.safe_load(WORLD.read_text())["world"]
    for geom in spec.geoms:
        if geom.name != "floor" and geom.contype and geom.conaffinity:
            geom.contype |= world["self_contact_bit"]
            geom.conaffinity |= world["self_contact_bit"]
    for first, second in world["collision_exclusions"]:
        spec.add_exclude(bodyname1=first, bodyname2=second)
    return spec


def load_model(scene, control, cfg):
    # Match the flat, repaired Q1 GetUp model and its actuator calibration.
    model = q1_scene_spec(scene).compile()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if (model.nq, model.nv, model.nu) != (29, 28, 22) or names != control["policy_joint_names"]:
        raise ValueError("The replay, actor and MuJoCo scene must use the trained Q1 joint order")
    if model.body("pelvis").id != 1:
        raise ValueError("The Q1 pelvis must be the root body")
    model.opt.timestep = cfg["physics_dt"]
    dofs = [model.jnt_dofadr[model.joint(name).id] for name in names]
    model.dof_armature[dofs] = control["armatures"]
    model.dof_frictionloss[dofs] = control["joint_friction"]
    model.dof_damping[dofs] = 0
    return model


def replay_states(model, export):
    with np.load(export / "successor_states.npz", allow_pickle=False) as archive:
        qpos, qvel, embedding = (archive[key] for key in ("qpos", "qvel", "embedding"))
    count = len(qpos)
    if count < 1 or (qpos.shape, qvel.shape, embedding.shape) != ((count, 29), (count, 28), (count, 256)):
        raise ValueError("Expected aligned Q1 successor qpos, qvel and 256-D embeddings")
    if not all(np.isfinite(arr).all() for arr in (qpos, qvel, embedding)):
        raise ValueError("Replay contains nonfinite states or embeddings")
    data = mj.MjData(model)
    torso = model.body("torso_link").id
    floor_z = model.geom_pos[model.geom("floor").id, 2]
    velocity = np.empty((count, 2))
    gyro = np.empty((count, 3))
    yaw, height, up = np.empty((3, count))
    for i, (q, v) in enumerate(zip(qpos, qvel, strict=True)):
        data.qpos[:] = q
        data.qvel[:] = v
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        mj.mj_subtreeVel(model, data)
        velocity[i] = data.subtree_linvel[torso, :2]
        gyro[i] = data.xmat[torso].reshape(3, 3).T @ data.cvel[torso, :3]
        yaw[i] = heading(data)
        height[i] = data.xpos[1, 2] - floor_z
        up[i] = data.xmat[torso, 8]
    return LocomotionState(velocity, yaw, height, up, gyro), embedding


def reset(sim, seed, cfg):
    rng = np.random.default_rng(seed)
    qpos = sim.model.qpos0.copy()
    yaw = rng.uniform(-np.pi, np.pi)
    qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    qpos[sim.qidx] = np.clip(
        sim.home + rng.uniform(-cfg["reset_joint_noise_rad"], cfg["reset_joint_noise_rad"], len(sim.home)),
        *sim.position_limits,
    )
    sim.reset(qpos)
    ground_gap = min((d.dist for d in sim.data.contact if sim.floor in d.geom), default=0.0)
    if ground_gap < -0.002:
        qpos[2] += -ground_gap + 0.0005
        sim.reset(qpos)
    return yaw


def run_batch(cases, model, control, actor, prompts, cfg):
    steps = round(cfg["horizon_s"] / cfg["control_dt"])
    sims = [G1Simulation(model, control, cfg) for _ in cases]
    start_yaw = np.array([reset(sim, seed, cfg) for sim, (_, seed) in zip(sims, cases, strict=True)])
    start_qpos = np.stack([sim.data.qpos.copy() for sim in sims])
    size = len(cases)
    qpos = np.empty((size, steps, model.nq), dtype=np.float32)
    root_xy = np.empty((size, steps, 2), dtype=np.float32)
    torso_xy = np.empty_like(root_xy)
    yaw, pelvis_height, torso_up, target_angle = np.empty((4, size, steps), dtype=np.float32)
    gyro = np.empty((size, steps, 3), dtype=np.float32)
    fallen = np.zeros((size, steps), dtype=bool)
    airborne = np.zeros_like(fallen)
    down_steps = np.zeros(size, dtype=int)
    fall_hold = max(1, round(cfg["fall_hold_s"] / cfg["control_dt"]))
    for step in range(steps):
        inputs = []
        for i, (sim, (command, _)) in enumerate(zip(sims, cases, strict=True)):
            current_yaw = heading(sim.data)
            world_angle = command.world_bearing(current_yaw, start_yaw[i])
            z = prompts.latent(command.speed, world_angle - np.rad2deg(current_yaw))
            inputs.append(sim.policy_input(z))
        actions = actor(np.concatenate(inputs))
        if not np.isfinite(actions).all():
            raise RuntimeError(f"Nonfinite actor output at control step {step}")
        for i, (sim, (command, _)) in enumerate(zip(sims, cases, strict=True)):
            posture = sim.step(actions[i])
            data = sim.data
            mj.mj_subtreeVel(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError(f"Nonfinite physics state for {cases[i]} at step {step}")
            qpos[i, step] = data.qpos
            root_xy[i, step] = data.qvel[:2]
            torso_xy[i, step] = data.subtree_linvel[sim.torso, :2]
            yaw[i, step] = heading(data)
            pelvis_height[i, step] = posture.pelvis_height
            torso_up[i, step] = posture.torso_up
            gyro[i, step] = data.xmat[sim.torso].reshape(3, 3).T @ data.cvel[sim.torso, :3]
            target_angle[i, step] = command.world_bearing(yaw[i, step], start_yaw[i])
            down = posture.pelvis_height < cfg["fall_height_m"] or posture.torso_up < cfg["fall_torso_up"]
            down_steps[i] = down_steps[i] + 1 if down else 0
            fallen[i, step] = (step > 0 and fallen[i, step - 1]) or down_steps[i] >= fall_hold
            airborne[i, step] = max(posture.foot_load) < 0.02 and not down
    return {
        "qpos": qpos, "initial_qpos": start_qpos, "initial_yaw_rad": start_yaw, "root_velocity_xy": root_xy,
        "torso_velocity_xy": torso_xy, "pelvis_yaw_rad": yaw, "pelvis_height_m": pelvis_height,
        "torso_up": torso_up, "torso_gyro": gyro, "target_direction_deg": target_angle,
        "fallen": fallen, "airborne": airborne,
    }


def angular_error_deg(vector, direction, speed):
    cosine = np.sum(vector * direction, axis=-1) / np.maximum(speed, 1e-8)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def episode_metrics(command, seed, trace, cfg):
    first = round(cfg["warmup_s"] / cfg["control_dt"])
    root = trace["root_velocity_xy"][first:]
    torso = trace["torso_velocity_xy"][first:]
    target = unit_direction(trace["target_direction_deg"][first:])
    speed = np.linalg.norm(root, axis=1)
    torso_speed = np.linalg.norm(torso, axis=1)
    moving = (speed >= cfg["min_direction_speed_m_s"]) & ~trace["fallen"][first:]
    if command.speed <= 0.01:
        moving[:] = False
    angle = angular_error_deg(root[moving], target[moving], speed[moving])
    net_error = None
    if command.frame == "world" and command.speed > 0.01 and moving.any():
        net_velocity = root.mean(axis=0)
        net_speed = np.linalg.norm(net_velocity)
        if net_speed >= cfg["min_direction_speed_m_s"]:
            net_error = float(angular_error_deg(net_velocity, target[0], net_speed))
    state = LocomotionState(
        trace["torso_velocity_xy"], trace["pelvis_yaw_rad"], trace["pelvis_height_m"],
        trace["torso_up"], trace["torso_gyro"],
    )
    relative = trace["target_direction_deg"] - np.rad2deg(trace["pelvis_yaw_rad"])
    return {
        "group": command.group, "frame": command.frame, "target_speed_m_s": command.speed,
        "command_direction_deg": command.angle, "seed": seed,
        "initial_yaw_deg": float(np.rad2deg(trace["initial_yaw_rad"])),
        "speed_m_s": float(speed.mean()), "speed_mae_m_s": float(np.abs(speed - command.speed).mean()),
        "signed_progress_m_s": float(np.sum(root * target, axis=1).mean()),
        "velocity_rmse_m_s": float(np.sqrt(np.mean(np.sum((root - command.speed * target) ** 2, axis=1)))),
        "direction_mae_deg": float(angle.mean()) if len(angle) else None,
        "direction_coverage": float(moving.mean()) if command.speed > 0.01 else None,
        "net_direction_error_deg": net_error,
        "torso_speed_m_s": float(torso_speed.mean()),
        "torso_speed_mae_m_s": float(np.abs(torso_speed - command.speed).mean()),
        "airborne_fraction": float((trace["airborne"][first:] & ~trace["fallen"][first:]).mean()),
        "fell": bool(trace["fallen"][-1]),
        "tutorial_return": float(locomotion_reward(state, command.speed, relative, cfg["standing_height_m"]).sum()),
    }


def grouped_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("group", "frame", "target_speed_m_s", "command_direction_deg"))
        groups[key].append(row)
    result = []
    for key, trials in groups.items():
        summary = dict(zip(("group", "frame", "target_speed_m_s", "command_direction_deg"), key, strict=True))
        summary.update(episodes=len(trials), falls=sum(row["fell"] for row in trials))
        for field in MEAN_FIELDS:
            values = [row[field] for row in trials if row[field] is not None]
            summary[field] = float(np.mean(values)) if values else None
        result.append(summary)
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(args):
    started = time.monotonic()
    cfg = yaml.safe_load(args.config.read_text())
    for field in ("horizon_s", "warmup_s"):
        if not np.isclose(cfg[field] / cfg["control_dt"], round(cfg[field] / cfg["control_dt"])):
            raise ValueError(f"{field} must be a multiple of the control period")
    if not 0 <= cfg["warmup_s"] < cfg["horizon_s"] or min(args.repetitions, args.batch_size) < 1:
        raise ValueError("Expected a measurement window and positive repetitions and batch size")
    if args.speed is not None and not 0 <= args.speed <= cfg["speed_knots_m_s"][-1]:
        raise ValueError("Requested speed is outside the configured prompt grid")
    commands = command_suite(cfg) if args.speed is None else [
        Command("single", args.frame, args.speed, args.direction_deg),
    ]
    cases = [(command, args.seed + rep) for command in commands for rep in range(args.repetitions)]
    run = args.output or ROOT / "outputs/q1_bfm_zero_steer" / (
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_seed{args.seed}_{uuid4().hex[:8]}"
    )
    metrics = run / "metrics"
    metrics.mkdir(parents=True)
    export = args.export.resolve(strict=True)
    manifest = json.loads((export / "manifest.json").read_text())
    for name in ("actor.onnx", "deploy_policy.yaml", "successor_states.npz"):
        if sha256(export / name) != manifest["sha256"][name]:
            raise ValueError(f"Asset hash mismatch: {export / name}")
    control = yaml.safe_load((export / "deploy_policy.yaml").read_text())
    model = load_model(args.scene, control, cfg)
    (run / "config.yaml").write_text(yaml.safe_dump({
        **cfg, "reward": args.reward, "commands": [vars(command) for command in commands],
        "seed": args.seed, "repetitions": args.repetitions,
    }, sort_keys=False))
    print(f"[run] {run}", flush=True)
    print(f"[checkpoint] {manifest['checkpoint']} {manifest.get('train_status')}", flush=True)
    feature, embedding = replay_states(model, export)
    table = SteeringLatents.infer(
        feature, embedding, cfg["speed_knots_m_s"], cfg["prompt_angle_step_deg"],
        cfg["standing_height_m"], cfg["latent_temperature"], args.reward,
    )
    np.savez_compressed(run / "steer_latents.npz", speeds_m_s=table.speeds, latents=table.latents)
    upright = standing_score(feature, cfg["standing_height_m"]) >= 0.90
    speeds = np.linalg.norm(feature.velocity_xy[upright], axis=1)
    if not len(speeds):
        raise ValueError("Replay has no near-standing successor states")
    replay_stats = {
        "sample_count": len(embedding), "upright_count": int(upright.sum()),
        "upright_speed_percentiles_m_s": dict(zip(
            ("median", "p90", "p95", "p99", "max"), np.percentile(speeds, [50, 90, 95, 99, 100]).tolist(), strict=True
        )),
        "upright_speed_at_least": {str(s): int(np.sum(speeds >= s)) for s in (1, 1.5, 2, 3, 4, 5)},
    }
    print(f"[replay] {json.dumps(replay_stats)}", flush=True)
    actor = Actor(export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    rows, batches = [], []
    for start in range(0, len(cases), args.batch_size):
        batch = cases[start:start + args.batch_size]
        trace = run_batch(batch, model, control, actor, table, cfg)
        batches.append(trace)
        for i, (cmd, seed) in enumerate(batch):
            rows.append(episode_metrics(cmd, seed, {key: value[i] for key, value in trace.items()}, cfg))
        print(f"[rollouts] {len(rows)}/{len(cases)} in {time.monotonic() - started:.1f} s", flush=True)
    write_csv(metrics / "episodes.csv", rows)
    grouped = grouped_metrics(rows)
    write_csv(metrics / "commands.csv", grouped)
    np.savez_compressed(metrics / "rollouts.npz", **{
        key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]
    })
    metadata = {
        "checkpoint": manifest, "export": str(export), "scene": str(args.scene.resolve()), "scene_sha256": sha256(args.scene),
        "phase": "zero_shot", "reward": args.reward, "provider": actor.session.get_providers()[0],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": args.device,
        "runtime_versions": {"ort": ort.__version__, "mujoco": mj.__version__, "numpy": np.__version__},
        "host": socket.gethostname(), "episodes": len(rows), "elapsed_wall_s": time.monotonic() - started,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    summary = {"metadata": metadata, "replay": replay_stats, "commands": grouped}
    (run / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (metrics / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"[complete] {metrics / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True, help="Q1 ONNX export containing successor qpos/qvel")
    parser.add_argument("--scene", type=Path, required=True, help="Flat Q1 collision MJCF")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "cpu-batch"), default="cpu")
    parser.add_argument("--reward", choices=("tutorial", "vector"), default="tutorial")
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--speed", type=float, help="Run just this speed instead of the benchmark suite")
    parser.add_argument("--direction-deg", type=float, default=0.0)
    parser.add_argument("--frame", choices=("ego", "world"), default="world")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
