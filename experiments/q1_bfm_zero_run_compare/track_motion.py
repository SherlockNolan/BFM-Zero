"""Evaluate direct, time-aligned BFM prompts from Q1 reference trajectories."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from experiments.g1_bfm_zero_getup.simulation import G1Simulation
from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_steer import evaluate as base
from experiments.q1_bfm_zero_steer.reward import project_z

from .compare import SmpActor, smp_control_config, smp_observation
from .gait import foot_strikes, posture_features
from .references import BackwardObservation, make_encoder, qvel_from_qpos, resample
from .references import verify_backward, with_heading_along_x, yaw_quaternion


PROMPTS = {"frame": (1, 1.0), "deploy_3": (3, 0.8), "native_8": (8, 1.0)}
PHASES = (0, 8, 16)
STEPS_PER_SECOND = 50


@dataclass
class Reference:
    name: str
    family: str
    qpos: np.ndarray
    qvel: np.ndarray
    horizon: int
    metadata: dict

    def info(self, dt):
        return {
            "name": self.name, "family": self.family, "horizon_s": self.horizon * dt,
            "speed_m_s": float((self.qpos[self.horizon, 0] - self.qpos[0, 0]) / (self.horizon * dt)),
            **self.metadata,
        }


def select_segment(qpos, fps, duration, speed_range, target):
    count = round(duration * fps)
    starts = np.arange(0, len(qpos) - count, 4)
    vx = (qpos[starts + count, :2] - qpos[starts, :2]) * fps / count
    speeds = np.linalg.norm(vx, axis=1)
    yaw = yaw_quaternion(qpos[:, 3:7])
    candidates = []
    for first, velocity, speed in zip(starts, vx, speeds, strict=True):
        if not speed_range[0] <= speed <= speed_range[1]:
            continue
        bearing = np.arctan2(velocity[1], velocity[0])
        angles = np.angle(np.exp(1j * (yaw[first:first + count + 1] - bearing)))
        face_p90 = np.rad2deg(np.quantile(np.abs(angles), 0.9))
        if face_p90 <= 38:
            rank = abs(speed - target) + face_p90 / 150
            candidates.append((rank, int(first), float(bearing)))
    if not candidates:
        return None
    rank, first, bearing = min(candidates)
    return rank, first, first + count, bearing


def dataset_refs(run_inputs, output_inputs, model, dt):
    info = json.loads((run_inputs / "inputs.json").read_text())["reference"]
    walk_fps = json.loads((output_inputs / "walk_fps.json").read_text())
    references = []
    for family, path, rates, window, horizon, speed_range, target in (
        ("lafan_run", run_inputs / "motions.npz",
         {k: v["fps"] for k, v in info["clips"].items()}, 2.55, 2.0, (1.25, 2.5), 1.8),
        ("lafan_walk", output_inputs / "walk.npz", walk_fps, 3.6, 3.0, (0.5, 1.0), 0.75),
    ):
        candidates = []
        with np.load(path, allow_pickle=False) as archive:
            for name in rates:
                clip = archive[name]
                selected = select_segment(clip, rates[name], window, speed_range, target)
                if selected is None:
                    continue
                rank, lo, hi, heading = selected
                positions = resample(with_heading_along_x(clip[lo:hi + 1], heading), rates[name], dt, 1.0)
                vel = qvel_from_qpos(model, positions, dt)
                entry = Reference(name, family, positions, vel, round(horizon / dt),
                                  {"source_frames": [lo, hi], "source_fps": rates[name]})
                candidates.append((rank, entry))
        candidates.sort(key=lambda row: row[0])
        references.extend(row[1] for row in candidates[:4 if family == "lafan_run" else 3])
    return references, info


def physical_reference(name, family, positions, velocity, horizon, metadata):
    displacement = positions[horizon, :2] - positions[0, :2]
    heading = float(np.arctan2(displacement[1], displacement[0]))
    positions = with_heading_along_x(positions, heading)
    velocity = velocity.copy()
    cos, sin = np.cos(heading), np.sin(heading)
    velocity[:, :2] = velocity[:, :2] @ np.array([[cos, -sin], [sin, cos]])
    return Reference(name, family, positions, velocity, horizon, metadata)


def forward_refs(run_dir, dt):
    summary = json.loads((run_dir / "summary.json").read_text())
    index = summary["order"].index("smp_forward")
    horizon = round(4 / dt)
    with np.load(run_dir / "rollouts.npz", allow_pickle=False) as data:
        qpos = data[f"{index}_qpos"]
        qvel = data[f"{index}_qvel"]
        lengths = data[f"{index}_steps"]
        loads = data[f"{index}_loads_physics"]
    refs = []
    for i, seed in enumerate(summary["holdout_seeds"]):
        if lengths[i] < 350:
            continue
        start = round(2 / dt)
        ref = physical_reference(f"smp_forward_{seed}", "smp_forward", qpos[i, start:], qvel[i, start:], horizon,
                                 {"source_checkpoint": summary["smp_checkpoint"]["path"], "source_frame": start,
                                  "source_seed": seed})
        ref.metadata["source_cadence_hz"] = contact_cadence(loads[i, start*4:(start+horizon)*4], 0.005)
        refs.append(ref)
    refs.append(physical_reference("smp_forward_from_stand", "smp_forward_start",
                                   qpos[0], qvel[0], horizon,
                                   {"source_checkpoint": summary["smp_checkpoint"]["path"], "source_frame": 0}))
    return refs


def contact_cadence(loads, physics_dt):
    contact = loads[:, :2] >= .05
    return sum(len(foot) for foot in foot_strikes(contact, physics_dt)) / max(len(loads) * physics_dt, physics_dt)


def steer_refs(model, control, cfg, inputs):
    control_info = json.loads((inputs / "steer/control.json").read_text())
    sim_control = smp_control_config(control, control_info)
    actor = SmpActor(inputs / "steer/smp_actor.npz")
    dt = cfg["control_dt"]
    horizon = round(4 / dt)
    results = []
    refs = []
    for i, speed in enumerate((1.5, 1.8, 2.0, 2.0)):
        sim = G1Simulation(model, sim_control, cfg)
        seed = 5900 + i
        base.reset(sim, seed, cfg)
        q = sim.data.qpos.copy()
        q[3:7] = (1, 0, 0, 0)
        sim.reset(q)
        poses, vels, loads = [q], [sim.data.qvel.copy()], []
        sim.substep_observer = lambda s: loads.append(s._ground_load()[:2])
        for _ in range(round(8 / dt)):
            rotation = sim.data.xmat[sim.pelvis].reshape(3, 3)
            yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
            obs = smp_observation(sim, speed, rotation, yaw)
            post = sim.step(actor(obs[None])[0])
            poses.append(sim.data.qpos.copy())
            vels.append(sim.data.qvel.copy())
            if post.pelvis_height < cfg["fall_height_m"] or post.torso_up < cfg["fall_torso_up"]:
                break
        qpos, qvel = np.stack(poses), np.stack(vels)
        start = round(2 / dt)
        if len(qpos) > start + horizon:
            along = (qpos[start + horizon, 0] - qpos[start, 0]) / (horizon * dt)
        else:
            along = None
        results.append({"command_m_s": speed, "seed": seed, "survived_s": (len(qpos) - 1) * dt,
                        "along_m_s": along})
        if len(qpos) > start + horizon + max(PHASES) + 8 and along >= .65:
            meta = {"source_checkpoint": control_info["checkpoint"]["path"], "source_seed": seed,
                    "source_command_m_s": speed, "source_frame": start,
                    "source_cadence_hz": contact_cadence(np.array(loads)[start*4:(start+horizon)*4], .005)}
            refs.append(physical_reference(f"smp_steer_{seed}", "smp_steer", qpos[start:], qvel[start:], horizon, meta))
    return refs, results


def prompt_sequence(embedding, horizon, discount):
    # Action at t receives a prompt from the subsequent reference state(s).
    indices = np.arange(len(embedding) - 1)[:, None] + 1 + np.arange(horizon)[None, :]
    mask = indices < len(embedding)
    weights = mask * discount ** np.arange(horizon)[None, :]
    combined = (embedding[np.minimum(indices, len(embedding) - 1)] * weights[:, :, None]).sum(axis=1)
    return project_z(combined).astype(np.float32)


@dataclass
class Trial:
    reference: Reference
    variant: str
    start: str
    offset: int
    prompts: np.ndarray
    sim: G1Simulation
    positions: list
    velocities: list
    loads: list
    root_lift_m: float = 0.0
    fall_at: int | None = None
    low_frames: int = 0


def make_trial(ref, variant, seq, start, offset, model, control, cfg):
    sim = G1Simulation(model, control, cfg)
    initial = ref.qpos[offset].copy()
    if start == "standing":
        base.reset(sim, 12121, cfg)
        yaw = yaw_quaternion(initial[None, 3:7])[0]
        initial[2:] = sim.data.qpos[2:]
        initial[3:7] = (np.cos(yaw/2), 0, 0, np.sin(yaw/2))
        vel = np.zeros(model.nv)
    else:
        vel = ref.qvel[offset].copy()
    initial[sim.qidx] = np.clip(initial[sim.qidx], *sim.position_limits)
    sim.reset(initial, vel)
    gap = min((c.dist for c in sim.data.contact if sim.floor in c.geom), default=0.)
    lift = 0.
    if gap < -.002:
        lift = -gap + .0005
        initial[2] += lift
        sim.reset(initial, vel)
    trial = Trial(ref, variant, start, offset, seq, sim, [initial.copy()], [vel.copy()], [], lift)
    sim.substep_observer = lambda s: trial.loads.append(s._ground_load()[:2])
    return trial


def simulate(trials, actor, cfg, batch_size):
    fall_hold = round(cfg["fall_hold_s"] / cfg["control_dt"])
    for begin in range(0, len(trials), batch_size):
        batch = trials[begin:begin + batch_size]
        for step in range(max(t.reference.horizon for t in batch)):
            active = [t for t in batch if t.fall_at is None and step < t.reference.horizon]
            if not active:
                break
            obs = np.concatenate([t.sim.policy_input(t.prompts[t.offset + step]) for t in active])
            for t, action in zip(active, actor(obs), strict=True):
                post = t.sim.step(action)
                qpos, qvel = t.sim.data.qpos, t.sim.data.qvel
                if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
                    raise ValueError(f"Non-finite physics state for {t.reference.name} at step {step}")
                t.positions.append(qpos.copy())
                t.velocities.append(qvel.copy())
                low = post.pelvis_height < cfg["fall_height_m"] or post.torso_up < cfg["fall_torso_up"]
                t.low_frames = t.low_frames + 1 if low else 0
                if t.low_frames >= fall_hold:
                    t.fall_at = step + 1
        print(f"Simulated {min(begin + batch_size, len(trials))}/{len(trials)} trials", flush=True)


def metrics(t, dt, physics_dt):
    ref = t.reference
    n = len(t.positions) - 1
    qpos = np.stack(t.positions)
    expected = ref.qpos[t.offset:t.offset + n + 1]
    full_reference = ref.qpos[t.offset:t.offset + ref.horizon + 1]
    duration = ref.horizon * dt
    target = (full_reference[-1, 0] - full_reference[0, 0]) / duration
    achieved = (qpos[-1, 0] - qpos[0, 0]) / duration
    cross_speed = ((qpos[-1, 1] - qpos[0, 1]) - (full_reference[-1, 1] - full_reference[0, 1])) / duration
    delta_yaw = yaw_quaternion(qpos[:, 3:7]) - yaw_quaternion(expected[:, 3:7])
    yaw_error = np.rad2deg(np.abs(np.angle(np.exp(1j * delta_yaw)))).mean()
    joint_error = np.rad2deg(np.sqrt(np.square(qpos[:, 7:] - expected[:, 7:]).mean()))
    speed_match = abs(achieved - target) <= max(.20, .2 * target)
    posture = posture_features(qpos[:max(2, n - fall_margin(t, dt) + 1)])
    return {
        "reference": ref.name, "family": ref.family, "prompt": t.variant,
        "start": t.start, "offset": t.offset, "horizon_s": duration, "survived": t.fall_at is None,
        "seconds_run": n * dt, "reference_speed_m_s": float(target), "along_m_s": float(achieved),
        "cross_error_m_s": float(cross_speed), "yaw_error_deg": float(yaw_error), "joint_rmse_deg": float(joint_error),
        "root_lift_m": t.root_lift_m, "cadence_steps_s": contact_cadence(np.stack(t.loads), physics_dt),
        "speed_and_stability": bool(t.fall_at is None and speed_match and abs(cross_speed) <= .2 and yaw_error <= 25),
        **posture,
    }


def fall_margin(trial, dt):
    return round(.2 / dt) if trial.fall_at is not None else 0


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["prompt"], row["start"])].append(row)
    result = []
    for (family, prompt, start), values in groups.items():
        stable = [r for r in values if r["survived"]]
        r = {"family": family, "prompt": prompt, "start": start,
             "trials": len(values), "survived": len(stable),
             "passes": sum(r["speed_and_stability"] for r in values)}
        for label in ("reference_speed_m_s", "along_m_s", "seconds_run", "joint_rmse_deg", "yaw_error_deg",
                      "root_lift_m", "cadence_steps_s", "hip_rom_deg", "shoulder_rom_deg"):
            r[label] = float(np.mean([row[label] for row in values]))
        r["survivor_cadence_steps_s"] = float(np.mean([row["cadence_steps_s"] for row in stable])) if stable else None
        result.append(r)
    return result


def test_export(path, references, ref_info, model, cfg, control, args, out):
    source = json.loads((path / "manifest.json").read_text())
    for name, expected in source["sha256"].items():
        if base.sha256(path / name) != expected:
            raise ValueError(f"Hash mismatch for {path / name}")
    actor = Actor(path / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    encoder = make_encoder(path / "backward.onnx")
    observations = BackwardObservation(model, control, ref_info["body_names"])
    parity = verify_backward(encoder, observations, path / "successor_states.npz")
    train_status = source.get("train_status") or json.loads((path / "train_status.json").read_text())
    name = str(train_status["learner_updates"])

    features = {}
    for ref in references:
        state, priv = observations.batch(ref.qpos, ref.qvel)
        features[ref.name] = encoder.run(None, {"state": state, "privileged_state": priv})[0]
    walk = next(ref for ref in references if ref.family == "lafan_walk")
    walk_z = project_z(features[walk.name].mean(axis=0)).astype(np.float32)
    trials = []
    for ref in references:
        embedded = features[ref.name]
        sequences = {key: prompt_sequence(embedded, *width) for key, width in PROMPTS.items()}
        if ref.family == "smp_forward_start":
            starts = [("reference_state", 0), ("standing", 0)]
        else:
            starts = [("reference_state", offset) for offset in PHASES] + [("standing", 0)]
        for (mode, seq), (start, offset) in product(sequences.items(), starts):
            trials.append(make_trial(ref, mode, seq, start, offset, model, control, cfg))
        if ref.family in ("lafan_run", "smp_forward", "smp_steer"):
            mean = project_z(embedded.mean(axis=0)).astype(np.float32)
            for variant, prompt in (("mean", mean), ("walk_z", walk_z)):
                for offset in PHASES:
                    seq = np.broadcast_to(prompt, (len(embedded) - 1, 256))
                    trials.append(make_trial(ref, variant, seq, "reference_state", offset, model, control, cfg))
    simulate(trials, actor, cfg, args.batch_size)
    rows = [metrics(t, cfg["control_dt"], cfg["physics_dt"]) for t in trials]
    with (out / f"rollouts_{name}.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    series = {}
    for i, trial in enumerate(trials):
        series[f"trial_{i:03d}_qpos"] = np.stack(trial.positions)
        series[f"trial_{i:03d}_qvel"] = np.stack(trial.velocities)
    np.savez_compressed(out / f"trajectories_{name}.npz", **series)

    # Change only z at the same observation and measure the resulting target shift.
    sim = G1Simulation(model, control, cfg)
    base.reset(sim, 1103, cfg)
    query = sim.policy_input(walk_z)
    z_rows = []
    scale = np.array([control["action_scale"][n] for n in control["policy_joint_names"]])
    walk_out = (actor(query)[0] * control["action_rescale"]).clip(-control["action_limit"], control["action_limit"]) * scale
    for ref in references:
        z = prompt_sequence(features[ref.name], 3, .8)[::5]
        queries = np.repeat(query, len(z), axis=0)
        queries[:, -256:] = z
        actions = (actor(queries) * control["action_rescale"]).clip(-control["action_limit"], control["action_limit"]) * scale
        z_rows.append({"reference": ref.name, "family": ref.family,
                       "cosine_to_walk_latent": float((z @ walk_z).mean() / 256),
                       "joint_target_difference_from_walk_deg": float(np.rad2deg(np.sqrt(np.square(actions - walk_out).mean())))})
    return {"train_status": train_status, "export": str(path), "verified_backward": parity,
            "groups": summarize(rows), "sensitivity": z_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, action="append", required=True)
    parser.add_argument("--run-inputs", type=Path, required=True)
    parser.add_argument("--forward-rollouts", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    control = yaml.safe_load((args.export[0] / "deploy_policy.yaml").read_text())
    for path in args.export[1:]:
        if control != yaml.safe_load((path / "deploy_policy.yaml").read_text()):
            raise ValueError("Cannot match physics across distinct deployment contracts")
    cfg = yaml.safe_load(base.CONFIG.read_text())
    dt = cfg["control_dt"]
    if not np.isclose(dt, 1 / STEPS_PER_SECOND):
        raise ValueError("Reference tracking requires 50 Hz control")
    model = base.load_model(args.scene, control, cfg)
    refs, ref_info = dataset_refs(args.run_inputs, args.output / "inputs", model, dt)
    refs.extend(forward_refs(args.forward_rollouts, dt))
    steer, steer_diag = steer_refs(model, control, cfg, args.output / "inputs")
    refs.extend(steer)
    print(json.dumps([r.info(dt) for r in refs], indent=2), flush=True)
    print("SMP steering rollouts:", steer_diag, flush=True)
    if not any(r.family == "lafan_run" for r in refs):
        raise ValueError("No LAFAN1 run segment passed reference selection")
    arrays = {}
    for r in refs:
        arrays[f"{r.name}_qpos"] = r.qpos
        arrays[f"{r.name}_qvel"] = r.qvel
    np.savez_compressed(args.output / "references.npz", **arrays)
    result = {"scene": str(args.scene), "scene_sha256": base.sha256(args.scene), "control_dt": dt,
              "device": args.device, "references": [r.info(dt) for r in refs],
              "lafan_source": ref_info["dataset"], "smp_steer_source_trials": steer_diag,
              "models": {}}
    for path in args.export:
        rows = test_export(path, refs, ref_info, model, cfg, control, args, args.output)
        result["models"][str(rows["train_status"]["learner_updates"])] = rows
        (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
