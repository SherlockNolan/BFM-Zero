"""Evaluate native PAiD kicks with the frozen official G1 BFM-Zero release."""

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
from uuid import uuid4

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

from experiments.g1_bfm_zero_getup.evaluate import DEFAULT_ACTOR, DEFAULT_ASSETS, ROOT, backward_map, project_z
from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_run_compare.references import BackwardObservation, qvel_from_qpos, resample, with_heading_along_x
from experiments.q1_bfm_zero_soccer.alignment import ReferenceAlignment
from experiments.q1_bfm_zero_soccer.evaluate import CONFIG as SOCCER_CONFIG, DEFAULT_SOCCER
from experiments.q1_bfm_zero_soccer.evaluate import combine, fingerprint, run_batch, write_json
from experiments.q1_bfm_zero_soccer.prompts import KickReference, replay_prompt
from experiments.q1_bfm_zero_soccer.scene import BallGeometry, append_soccer_ball, unit


DEFAULT_MOTIONS = DEFAULT_SOCCER / "assets/motions"
CONFIG = Path(__file__).with_name("configs") / "eval.yaml"
SCENE = "bfm_zero_inference_code/g1_for_reward_inference.xml"
ROTATE_Y_TO_X = np.array([[0., 1.], [-1., 0.]])


def released_observation(robot, control):
    names = tuple(robot.body(i).name for i in range(1, robot.nbody))
    bodies = [name for name in names if not (name.startswith("dummy") or name.endswith("hand") or name == "head_link")]
    # The released example replay uses unscaled body-frame angular velocity for B.
    return BackwardObservation(robot, control, bodies, gyro_scale=1.)


def audit_backward(observation, replay, weights):
    state, privileged = observation.batch(replay["qpos"][::4], replay["qvel"][::4])
    expected = replay["next_obs.privileged_state"][::4]
    actual_z = backward_map(state, privileged, weights)
    expected_z = backward_map(replay["next_obs.state"][::4], expected, weights)
    error = np.abs(privileged - expected)
    position_mae = float(error[:, 1:91].mean())
    orientation_mae = float(error[:, 91:277].mean())
    cosine = float(np.median((actual_z * expected_z).sum(axis=1) / 256))
    # The recorded successor observations are one control step after the saved reset states.
    if position_mae > .02 or orientation_mae > .05 or cosine < .85:
        raise ValueError(f"G1 replay observation mismatch {position_mae=}, {orientation_mae=}, {cosine=}")
    return dict(position_mae_m=position_mae, orientation_mae=orientation_mae, embedding_cosine_median=cosine)


def read_native_motion(path, observation, cfg):
    with np.load(path, allow_pickle=False) as data:
        if data["joint_pos"].shape[1:] != (29,) or data["body_pos_w"].shape[1:] != (30, 3):
            raise ValueError(f"Expected the native G1 PAiD layout in {path}")
        source_order = (data["joint_names"].tolist() if "joint_names" in data.files
                        else cfg["native_joint_names"])
        model = observation.model
        joint_order = [source_order.index(model.joint(j).name) for j in range(1, model.njnt)]
        qpos = np.c_[data["body_pos_w"][:, 0], data["body_quat_w"][:, 0], data["joint_pos"][:, joint_order]]
        feet = data["body_pos_w"][:, [18, 19]].copy()
        nominal_ball = np.r_[data["body_pos_w"][-1, 7, :2] @ ROTATE_Y_TO_X, cfg["ball_radius_m"]]
        fps = float(data["fps"].item())
        leg = str(data["kick_leg"].item())
    if leg not in ("left", "right") or fps <= 0 or not np.isfinite(qpos).all():
        raise ValueError(f"Invalid native motion in {path}")
    # Rotate the entire setup with the target so raw PAiD -Y becomes benchmark +X.
    origin = qpos[0, :2] @ ROTATE_Y_TO_X
    qpos = with_heading_along_x(qpos, -np.pi / 2)
    qpos[:, :2] += origin
    feet[:, :, :2] = feet[:, :, :2] @ ROTATE_Y_TO_X
    foot_ids = [model.body(f"{name}_ankle_roll_link").id for name in ("left", "right")]
    checks = np.arange(0, len(qpos), max(1, len(qpos) // 12))
    errors = []
    for frame in checks:
        observation.data.qpos[:] = qpos[frame]
        mj.mj_kinematics(model, observation.data)
        errors.append(np.linalg.norm(observation.data.xpos[foot_ids] - feet[frame], axis=1).max())
    fk_error = float(max(errors))
    if fk_error > .015:
        raise ValueError(f"Native G1 ankle FK check failed on {path.name}: {fk_error:.4f} m")
    qpos = resample(qpos, fps, cfg["control_dt"], 1.)
    qvel = qvel_from_qpos(model, qpos, cfg["control_dt"])
    return leg, nominal_ball, qpos, qvel, fk_error


def strike_frame(qpos, ball, leg, geometry, cfg):
    data, model = geometry.data, geometry.model
    foot_id = model.body(f"{leg}_ankle_roll_link").id
    direction = unit(np.asarray(cfg["goal_xy_m"]) - ball[:2])
    data.qpos[geometry.ball_q:geometry.ball_q + 3] = ball
    gaps, feet = [], []
    for pose in qpos:
        data.qpos[:geometry.ball_q] = pose
        mj.mj_kinematics(model, data)
        feet.append(data.xpos[foot_id, :2].copy())
        gaps.append(min(mj.mj_geomDistance(model, data, int(geom), geometry.ball_geom, 1., None)
                        for geom in geometry.foot_geoms[leg]))
    gaps = np.asarray(gaps)
    forward = np.gradient(np.asarray(feet) @ direction, cfg["control_dt"])
    candidates = np.flatnonzero(forward > .5)
    if not candidates.size:
        raise ValueError(f"No forward swing of the {leg} foot")
    reachable = candidates[gaps[candidates] <= .003]
    frame = int(reachable[0] if reachable.size else candidates[np.argmin(gaps[candidates])])
    return frame, float(gaps[frame])


def build_prompts(ref, features, privileged, names, replay, embedding, cfg, official_horizon):
    frames = np.arange(len(features))
    prompts = {}
    for horizon, discount in ((3, cfg["motion_lookahead_discount"]), (official_horizon, 1.)):
        offsets = np.arange(horizon)
        indices = np.minimum(frames[:, None] + offsets, frames[-1])
        prompts[f"sequence_{horizon}"] = project_z(np.einsum("ftd,t->fd", features[indices], discount ** offsets))
    dt = cfg["control_dt"]
    first = max(0, ref.strike - round(.20 / dt))
    last = min(len(features), ref.strike + round(.16 / dt) + 1)
    prompts["strike_mean"] = project_z(features[first:last].mean(axis=0))
    rewards = replay_prompt(replay, privileged, names, ref.leg, ref.strike)
    prompts["replay_reward"] = project_z(rewards @ embedding)
    return replace(ref, prompts=prompts, replay_support={"samples": len(rewards), "best_weight": float(rewards.max())})


def load_references(root, observation, geometry, weights, replay, cfg, official_horizon, clips):
    paths = sorted(path for group in ("soccer-standard", "soccer-stylized") for path in (root / group).glob("*.npz"))
    if len(paths) != 13:
        raise ValueError(f"Expected the 13 original PAiD motion files under {root}")
    if clips:
        paths = [path for path in paths if path.stem in clips]
        if {path.stem for path in paths} != set(clips):
            raise ValueError(f"Unknown motion in {clips}")
    replay_privileged = replay["next_obs.privileged_state"]
    embedding = backward_map(replay["next_obs.state"], replay_privileged, weights)
    names = tuple(observation.model.body(int(i)).name for i in observation.bodies)
    alignment = ReferenceAlignment(geometry, cfg)
    nominal, aligned, annotations = [], [], {}
    for path in paths:
        leg, ball, qpos, qvel, fk_error = read_native_motion(path, observation, cfg)
        frame, gap = strike_frame(qpos, ball, leg, geometry, cfg)
        group = "paid_standard" if path.parent.name == "soccer-standard" else "paid_stylized"
        ref = KickReference(path.stem, group, leg, ball, frame, qpos, qvel, {}, str(path),
                            fingerprint(path)["sha256"], {})
        placed, info = alignment.place(ref)
        state, privileged = observation.batch(qpos, qvel)
        features = backward_map(state, privileged, weights)
        nominal.append(build_prompts(ref, features, privileged, names, replay_privileged, embedding, cfg, official_horizon))
        if placed is not None:
            aligned.append(build_prompts(placed, features, privileged, names, replay_privileged, embedding, cfg, official_horizon))
        annotations[ref.name] = dict(info, ankle_fk_max_m=fk_error, native_strike_frame=frame, nominal_gap_m=gap)
        print(f"{ref.name} {leg} frame={frame} gap={gap:+.3f}m alignment={info.get('translation_m')}", flush=True)
    return nominal, aligned, annotations


def checked_actor(actor_path, device, stand, replay):
    actor = Actor(actor_path, device, gpu_memory_limit_mb=768)
    cpu = Actor(actor_path, "cpu")
    sample = np.zeros((6, 721), np.float32)
    sample[:, :64] = replay["next_obs.state"][:6]
    sample[:, 64:93] = replay["next_obs.last_action"][:6]
    sample[:, -256:] = stand
    delta = float(np.max(np.abs(actor(sample) - cpu(sample))))
    if delta > .0002:
        raise ValueError(f"The batched G1 actor disagrees with the original ONNX: {delta}")
    return actor, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--motions", type=Path, default=DEFAULT_MOTIONS)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--clip", action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args()
    cfg = {**yaml.safe_load(SOCCER_CONFIG.read_text()), **yaml.safe_load(args.config.read_text())}
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.case:
        if set(args.case).difference(cfg["cases"]):
            parser.error("Unknown --case")
        cfg["cases"] = {case: cfg["cases"][case] for case in args.case}
    cfg["seeds"] = args.seed or cfg["seeds"]
    actor_path, assets, motions = (path.resolve() for path in (args.actor, args.assets, args.motions))
    release = json.loads((assets / "manifest.json").read_text())
    for name, digest in release["sha256"].items():
        if fingerprint(assets / name)["sha256"] != digest:
            raise ValueError(f"Release input checksum mismatch: {name}")
    actor_file = fingerprint(actor_path)
    actor_release = json.loads((DEFAULT_ACTOR.parent / "manifest.json").read_text())
    if (actor_file["sha256"] != actor_release["file"]["sha256"]
        or release["model_revision"] != actor_release["source"]["revision"]):
        raise ValueError("The G1 actor and backward map must be from the same official release")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_seed{cfg['seeds'][0]}_{uuid4().hex[:8]}"
    output = ROOT / "outputs/g1_bfm_zero_soccer" / run_id
    (output / "metrics").mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Run {output}", flush=True)

    scene = assets / SCENE
    spec = mj.MjSpec.from_file(str(scene))
    robot = spec.compile()
    robot.opt.timestep = cfg["physics_dt"]
    control = yaml.safe_load((assets / "deploy_policy.yaml").read_text())
    model = append_soccer_ball(spec, robot, cfg)
    geometry = BallGeometry(model)
    if (robot.nq, robot.nv, robot.nu) != (36, 35, 29) or not all(len(gs) == 4 for gs in geometry.foot_geoms.values()):
        raise ValueError("Expected the official 29-DoF G1 and four point colliders per foot")
    observation = released_observation(robot, control)
    stand = np.load(assets / "z_stand.npy", allow_pickle=False).reshape(256)
    horizon = json.loads((assets / "model_config.json").read_text())["seq_length"]
    with np.load(assets / "sample_data.npz", allow_pickle=False) as replay, np.load(
        assets / "backward_encoder.npz", allow_pickle=False,
    ) as weights:
        audit = audit_backward(observation, replay, weights)
        actor, parity = checked_actor(actor_path, args.device, stand, replay)
        print(f"Actor {actor.session.get_providers()[0]} parity={parity:.2g}, backward audit {audit}", flush=True)
        nominal, aligned, annotations = load_references(motions, observation, geometry, weights, replay, cfg, horizon, args.clip)
    meta = dict(
        run_id=run_id, robot="Unitree G1 29 DoF", actor=actor_file, release=release,
        robot_scene=fingerprint(scene), backward_observation=audit, actor_batch_max_abs=parity,
        provider=actor.session.get_providers()[0], onnxruntime=ort.__version__, mujoco=mj.__version__,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), no_weight_updates=True,
        source_world_yaw_rotation_deg=90, reference_clips={ref.name: ref.metadata() for ref in nominal},
        geometry_alignment=annotations, rollout_columns=dict(robot_qpos=[0, robot.nq], qpos=[0, model.nq],
            ball_velocity_xy=[model.nq, model.nq + 2], feet_xyz=[model.nq + 2, model.nq + 8],
            foot_load=[model.nq + 8, model.nq + 10], torso_up=model.nq + 10),
    )
    write_json(output / "metadata.json", meta)
    jobs = [
        (ref, case, method, seed)
        for case, methods in cfg["cases"].items()
        for ref, method, seed in product(aligned if case.startswith("aligned_") else nominal, methods, cfg["seeds"])
    ]
    if not jobs:
        raise ValueError("No strikeable clips for the requested cases")
    print(f"Evaluating {len(jobs)} physics rollouts, aligned {len(aligned)}/{len(nominal)} references", flush=True)
    rows, records = [], []
    for offset in range(0, len(jobs), args.batch_size):
        batch_rows, batch_records = run_batch(
            jobs[offset:offset + args.batch_size], model, control, cfg, actor, stand, geometry, offset,
        )
        rows.extend(batch_rows)
        records.extend(batch_records)
        print(f"Completed {len(rows)}/{len(jobs)}", flush=True)
    with (output / "metrics/episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lengths = np.asarray([len(trace) for trace in records])
    trace = np.full((len(records), lengths.max(), records[0].shape[-1]), np.nan, np.float32)
    for i, record in enumerate(records):
        trace[i, :len(record)] = record
    np.savez_compressed(output / "metrics/rollouts.npz", lengths=lengths, trace=trace)
    summary = {
        case: {
            method: {
                foot: combine([row for row in rows if row["case"] == case and row["method"] == method
                               and (foot == "all" or row["requested_foot"] == foot)])
                for foot in ("left", "right", "all")
            }
            for method in methods
        }
        for case, methods in cfg["cases"].items()
    }
    write_json(output / "metrics/summary.json", summary)
    write_json(output / "metadata.json", dict(meta, status="completed", episodes=len(rows)))
    print(f"Results {output / 'metrics/summary.json'}", flush=True)


if __name__ == "__main__":
    main()
