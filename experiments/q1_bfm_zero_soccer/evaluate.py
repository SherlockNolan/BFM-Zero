"""Evaluate frozen Q1 BFM-Zero prompts in reference-aligned soccer scenes."""

import argparse
import csv
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_run_compare.references import BackwardObservation, make_encoder, verify_backward
from experiments.q1_bfm_zero_steer import evaluate as steer
from experiments.q1_bfm_zero_steer.reward import project_z

from .alignment import ReferenceAlignment
from .prompts import load_references
from .scene import BallGeometry, KickEpisode, append_ball


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("configs") / "eval.yaml"
SOURCE_ASSETS = Path("/pfs/pfs-oHNwH0/zhangyu/code")
DEFAULT_EXPORT = ROOT / "artifacts/exports/20261208T100715Z_q1_steer_inputs_7bc1d31c/q1_latest"
DEFAULT_SCENE = SOURCE_ASSETS / "HumanoidPlayground/assets/robots/q1/q1_bfm_zero_repaired.xml"
DEFAULT_SOCCER = SOURCE_ASSETS / "HumanoidSoccer"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def fingerprint(path):
    return {"path": str(path.resolve()), "sha256": steer.sha256(path)}


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def run_batch(jobs, model, control, cfg, actor, stand, geometry, offset):
    episodes = [KickEpisode(model, control, cfg, *job, geometry) for job in jobs]
    active = episodes
    while active:
        input_batch = np.concatenate([ep.sim.policy_input(ep.latent(stand)) for ep in active])
        actions = actor(input_batch)
        active = [ep for ep, action in zip(active, actions, strict=True) if ep.step(action, geometry)]
    return [ep.metrics(offset + i) for i, ep in enumerate(episodes)], [np.asarray(ep.records, np.float32) for ep in episodes]


def combine(rows):
    valid = [row for row in rows if not row["initial_overlap"]]
    metrics = dict(episodes=len(rows), valid=len(valid), invalid_overlap=len(rows) - len(valid))
    for key in ("touched", "correct", "directed", "balanced_directed", "hit_goal"):
        metrics[key] = sum(row[key] for row in valid)
    metrics["survived"] = sum(row["fall_s"] is None for row in valid)
    metrics["reference_reachable"] = sum(
        row["reference_min_gap_m"] is not None and row["reference_min_gap_m"] <= .001 for row in valid
    )
    for key in ("min_striking_foot_gap_m", "strike_joint_rmse_rad", "peak_striking_foot_speed_m_s"):
        field = [row[key] for row in valid if row[key] is not None]
        metrics[f"median_{key}"] = float(np.median(field)) if field else None
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soccer", type=Path, default=DEFAULT_SOCCER)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--case", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--limit", type=int, help="Only use the first N references for a smoke run")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit <= 17):
        parser.error("Batch size must be positive and the clip limit must lie between 1 and 17")
    start_time = time.monotonic()
    soccer = args.soccer.resolve()
    scene = args.scene.resolve()
    export = args.export.resolve()
    mu_cfg = yaml.safe_load(steer.CONFIG.read_text())
    cfg = {**mu_cfg, **yaml.safe_load(args.config.read_text())}
    soccer_cfg_path = soccer / "experiments/q1_run_kick/configs/smp_run_kick_stage2.yaml"
    soccer_cfg = yaml.safe_load(soccer_cfg_path.read_text())
    cfg.update(
        ball_radius_m=soccer_cfg["task"]["ball_radius_m"], ball_mass_kg=soccer_cfg["task"]["ball_mass_kg"],
        late_lead_s=soccer_cfg["task"]["kick_lead_s"],
        rolling_speed_m_s=soccer_cfg["curriculum"]["ranges"]["incoming_spawn_speed_m_s"]["initial"],
        rolling_heading_offset_deg=soccer_cfg["curriculum"]["ranges"]["incoming_angle_offset_deg"]["initial"],
    )
    if args.case:
        if set(args.case).difference(cfg["cases"]):
            parser.error("Unrecognized scenario in --case")
        cfg["cases"] = {key: cfg["cases"][key] for key in args.case}
    cfg["seeds"] = args.seed or cfg["seeds"]
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_seed{cfg['seeds'][0]}_{uuid4().hex[:8]}"
    output = ROOT / "outputs/q1_bfm_zero_soccer" / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics").mkdir()
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Run directory {output}", flush=True)

    manifest = json.loads((export / "manifest.json").read_text())
    for name in ("actor.onnx", "backward.onnx", "successor_states.npz", "deploy_policy.yaml"):
        if steer.sha256(export / name) != manifest["sha256"][name]:
            raise ValueError(f"Export checksum mismatch for {name}")
    control = yaml.safe_load((export / "deploy_policy.yaml").read_text())
    robot = steer.load_model(scene, control, cfg)
    model = append_ball(scene, robot, cfg)
    geometry = BallGeometry(model)
    skeleton_manifest = ROOT / "datasets/lafan1-q1/manifest.json"
    body_names = json.loads(skeleton_manifest.read_text())["skeleton"]["body_names"]
    observe = BackwardObservation(robot, control, body_names)
    encoder = make_encoder(export / "backward.onnx")
    replay = export / "successor_states.npz"
    parity = verify_backward(encoder, observe, replay)
    references = load_references(soccer, observe, encoder, replay, cfg, args.limit)
    aligned_refs, alignment_records = [], {}
    if any(case.startswith("aligned_") for case in cfg["cases"]):
        alignment = ReferenceAlignment(geometry, cfg)
        for ref in references:
            aligned, info = alignment.place(ref)
            alignment_records[ref.name] = info
            if aligned is not None:
                aligned_refs.append(aligned)
        if not aligned_refs:
            raise RuntimeError("No geometry-aligned reference contacts found")
        print(f"Aligned ball placements for {len(aligned_refs)}/{len(references)} motion clips", flush=True)
    qstand = robot.qpos0.copy()
    qstand[observe.qidx] = observe.home
    state, privileged = observe.batch(qstand[None], np.zeros((1, robot.nv)))
    stand = project_z(encoder.run(None, {"state": state, "privileged_state": privileged})[0][0])
    actor = Actor(export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)

    meta = dict(
        run_id=run_id, bfm_revision=revision(ROOT), soccer_revision=revision(soccer),
        source_export=str(export), export_manifest=manifest, robot_scene=fingerprint(scene),
        soccer_recipe=fingerprint(soccer_cfg_path),
        soccer_ball_implementation=fingerprint(soccer / "src/soccer/sim2sim/assets.py"),
        skeleton_manifest=fingerprint(skeleton_manifest), backward_parity=parity,
        provider=actor.session.get_providers()[0], cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        reference_clips={ref.name: ref.metadata() for ref in references},
        geometry_alignment=alignment_records,
        evaluation_sources={
            name: fingerprint(Path(__file__).with_name(name))
            for name in ("evaluate.py", "alignment.py", "scene.py", "prompts.py")
        },
        reference_order=[ref.name for ref in references], smoke_clip_limit=args.limit,
        rollout_columns=dict(qpos=[0, model.nq], ball_velocity_xy=[model.nq, model.nq + 2],
                             feet_xyz=[model.nq + 2, model.nq + 8], foot_load=[model.nq + 8, model.nq + 10],
                             torso_up=model.nq + 10),
        optimization_updates=0, rollout_latent_search=False,
    )
    write_json(output / "metadata.json", meta)
    jobs = [
        (ref, case, method, seed)
        for case, methods in cfg["cases"].items()
        for method, ref, seed in product(
            methods, aligned_refs if case.startswith("aligned_") else references, cfg["seeds"],
        )
    ]
    print(f"Beginning {len(jobs)} deterministic-policy rollouts with paired resets", flush=True)
    rows, records = [], []
    for offset in range(0, len(jobs), args.batch_size):
        batch_rows, batch_records = run_batch(
            jobs[offset:offset + args.batch_size], model, control, cfg, actor, stand, geometry, offset,
        )
        rows.extend(batch_rows)
        records.extend(batch_records)
        print(f"Completed {len(rows)}/{len(jobs)} physics rollouts", flush=True)
    with (output / "metrics/episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lengths = np.array([len(record) for record in records])
    trace = np.full((len(records), lengths.max(), records[0].shape[-1]), np.nan, dtype=np.float32)
    for i, record in enumerate(records):
        trace[i, :len(record)] = record
    np.savez_compressed(output / "metrics/rollouts.npz", lengths=lengths, trace=trace)
    summary = {
        case: {
            method: combine([row for row in rows if row["case"] == case and row["method"] == method])
            for method in methods
        }
        for case, methods in cfg["cases"].items()
    }
    write_json(output / "metrics/summary.json", summary)
    write_json(output / "metadata.json", dict(meta, elapsed_s=time.monotonic() - start_time, status="completed"))
    print(f"Results {output / 'metrics/summary.json'}", flush=True)


if __name__ == "__main__":
    main()
