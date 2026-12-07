"""Evaluate reward-conditioned get-up with frozen official BFM-Zero G1 weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

from .reward import inference_reward, is_standing, potential, step_reward
from .simulation import G1Simulation, POSE_AXES


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_ACTOR = ROOT / "artifacts/exports/20261207T034610Z_g1_bfm_zero_official_8245083f/FBcprAuxModel.onnx"
DEFAULT_ASSETS = ROOT / "scratch/g1_bfm_zero_getup/upstream"


def project_z(value):
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12) or not np.isfinite(norm).all():
        raise ValueError("Invalid norm for reward latent")
    return (16 * value / norm).astype(np.float32)


def backward_map(state, privileged, weights):
    normalized = []
    for name, obs in (("state", state), ("privileged_state", privileged)):
        prefix = f"_obs_normalizer._normalizers.{name}._normalizer.running_"
        normalized.append((obs - weights[prefix + "mean"]) / np.sqrt(weights[prefix + "var"] + 1e-5))
    obs = np.concatenate(normalized, axis=-1)
    prefix = "_backward_map.net."
    hidden = obs @ weights[prefix + "0.weight"].T + weights[prefix + "0.bias"]
    hidden = (hidden - hidden.mean(axis=-1, keepdims=True)) / np.sqrt(hidden.var(axis=-1, keepdims=True) + 1e-5)
    hidden = np.tanh(hidden * weights[prefix + "1.weight"] + weights[prefix + "1.bias"])
    return project_z(hidden @ weights[prefix + "3.weight"].T + weights[prefix + "3.bias"])


def load_latents(directory, config):
    with np.load(directory / "sample_data.npz") as samples, np.load(directory / "backward_encoder.npz") as weights:
        privileged = samples["next_obs.privileged_state"]
        scores = inference_reward(privileged, config["inference"])
        features = backward_map(samples["next_obs.state"], privileged, weights)
    scaled = config["inference"]["softmax_temperature"] * scores
    softmax = np.exp(scaled - scaled.max())
    softmax /= softmax.sum()
    prompts = {
        "official_stand": np.load(directory / "z_stand.npy"),
        "getup_reward": project_z((scores * softmax) @ features),
        "getup_reward_linear": project_z(scores @ features),
    }
    return prompts, scores


def run_episode(model, control, cfg, actor, method, latent, family, case, qpos):
    sim = G1Simulation(model, control, cfg)
    pose = sim.reset(qpos)
    steps = round(cfg["horizon_seconds"] / cfg["control_dt"])
    held_steps = round(cfg["hold_seconds"] / cfg["control_dt"])
    initial_height = pose.pelvis_height
    previous_phi = potential(pose.pelvis_height, pose.head_height, pose.torso_up, cfg["inference"])
    trace = [sim.data.qpos.copy()]
    series = [[pose.pelvis_height, pose.head_height, pose.torso_up, *pose.foot_load, 0, 0.0]]
    hold = longest = 0
    success = headstand = invalid = False
    return_sum = 0.0
    high = pose.pelvis_height

    for step in range(1, steps + 1):
        action, = actor.run(["action"], {"actor_obs": sim.policy_input(latent)})
        if np.isfinite(action).all():
            pose = sim.step(action[0])
            invalid = not (
                np.isfinite(sim.data.qpos).all() and np.isfinite(sim.data.qvel).all()
                and np.isclose(sim.data.time, step * cfg["control_dt"], rtol=0, atol=1e-6)
            )
        else:
            invalid = True
        standing = not invalid and is_standing(pose, cfg["standing"])
        hold = hold + 1 if standing else 0
        longest = max(longest, hold)
        high = max(high, pose.pelvis_height)
        new_headstand = (
            not headstand and pose.torso_up < -0.5
            and pose.pelvis_height - pose.head_height > 0.20
            and pose.head_load > cfg["reward"]["headstand_min_load_bw"]
        )
        headstand |= new_headstand
        success = hold >= held_steps
        reward, previous_phi = step_reward(
            pose, previous_phi, standing, sim.torque, sim.torque_limits, cfg,
            success=success and not headstand, timeout=step == steps and not success,
            invalid=invalid, new_headstand=new_headstand,
        )
        return_sum += reward
        if not invalid:
            trace.append(sim.data.qpos.copy())
            series.append([pose.pelvis_height, pose.head_height, pose.torso_up, *pose.foot_load, hold, reward])
        if success or invalid:
            break

    result = {
        "method": method, "reset": family, "case": case,
        "success": success, "no_headstand_success": success and not headstand,
        "headstand": headstand, "invalid": invalid,
        "hold_seconds": round(longest * cfg["control_dt"], 3),
        "success_time_s": round(step * cfg["control_dt"], 3) if success else None,
        "pelvis_initial_m": initial_height, "pelvis_peak_m": high,
        "pelvis_final_m": float(trace[-1][2]), "episode_return": return_sum,
    }
    return result, np.asarray(trace, dtype=np.float32), np.asarray(series, dtype=np.float32)


def grouped_results(rows):
    summaries = {}
    for method in sorted({row["method"] for row in rows}):
        tests = [row for row in rows if row["method"] == method and row["reset"] != "upright"]
        summaries[method] = {
            group: {
                "episodes": len(group_rows),
                "success": sum(r["success"] for r in group_rows),
                "no_headstand_success": sum(r["no_headstand_success"] for r in group_rows),
                "longest_hold_s": max(r["hold_seconds"] for r in group_rows),
                "average_return": float(np.mean([r["episode_return"] for r in group_rows])),
            }
            for group in (*POSE_AXES, "overall")
            if (group_rows := [r for r in tests if group in ("overall", r["reset"])])
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "configs/eval.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases-per-pose", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--latents", type=Path, help="Optional named fixed latents in NPZ for the same evaluation")
    args = parser.parse_args()
    if args.cases_per_pose < 1 or args.workers < 1:
        parser.error("cases and workers must be positive")

    now = datetime.now(timezone.utc)
    run = args.output or ROOT / "outputs" / "g1_bfm_zero_getup" / f"{now:%Y%m%dT%H%M%SZ}_seed{args.seed}_{uuid4().hex[:8]}"
    (run / "metrics").mkdir(parents=True)
    cfg = yaml.safe_load(args.config.read_text())
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    assets = args.assets.resolve()
    onnx = args.actor.resolve()
    xml = assets / "bfm_zero_inference_code/g1_for_reward_inference.xml"
    control = yaml.safe_load((assets / "deploy_policy.yaml").read_text())
    model = mj.MjModel.from_xml_path(str(xml))
    model.opt.timestep = cfg["physics_dt"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    actor = ort.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
    if [(x.name, x.shape, x.type) for x in actor.get_inputs()] != [("actor_obs", [1, 721], "tensor(float)")]:
        raise ValueError("Expected released 29 DoF BFM-Zero ONNX input actor_obs[1,721]")
    if [(x.name, x.shape) for x in actor.get_outputs()] != [("action", [1, 29])]:
        raise ValueError("Expected released 29 DoF BFM-Zero ONNX output action[1,29]")
    prompts, scores = load_latents(assets, cfg)
    if args.latents:
        with np.load(args.latents) as extra:
            for name in extra.files:
                if name in prompts or extra[name].shape != (256,):
                    raise ValueError(f"Invalid extra latent {name}")
                prompts[name] = project_z(extra[name])
    np.savez(run / "latents.npz", **prompts)

    meta = {
        "started_at": now.isoformat(), "seed": args.seed, "robot": "Unitree G1 29 DoF",
        "actor": str(onnx), "actor_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "assets": json.loads((assets / "manifest.json").read_text()),
        "mujoco": mj.__version__, "onnxruntime": ort.__version__, "simulator": "MuJoCo",
        "cases_per_pose": args.cases_per_pose,
        "inference_sample_count": int(scores.size),
        "inference_reward_range": [float(scores.min()), float(scores.max())],
        "inference_reward_max_sample": int(scores.argmax()),
    }
    (run / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Run {run}", flush=True)

    reset_generator = G1Simulation(model, control, cfg)
    rng = np.random.default_rng(args.seed)
    cases = [("upright", 0, reset_generator.settled_pose("upright", rng))]
    cases.extend(
        (family, i, reset_generator.settled_pose(family, rng))
        for family in POSE_AXES for i in range(args.cases_per_pose)
    )
    jobs = [(method, z, *case) for case in cases for method, z in prompts.items()]

    def evaluate(job):
        return run_episode(model, control, cfg, actor, *job)

    rows = []
    traces = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, qpos, series in executor.map(evaluate, jobs):
            key = f"{row['method']}__{row['reset']}__{row['case']:02d}"
            rows.append(row)
            traces[f"{key}__qpos"] = qpos
            traces[f"{key}__scalars"] = series
            print(
                f"{key} success={row['success']} hold={row['hold_seconds']:.2f}s "
                f"pelvis={row['pelvis_final_m']:.3f}m return={row['episode_return']:.2f}",
                flush=True,
            )

    with (run / "metrics/episodes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = grouped_results(rows)
    (run / "metrics/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(run / "trajectories.npz", **traces)
    for method, metrics in summary.items():
        print(f"{method}: {metrics['overall']}", flush=True)


if __name__ == "__main__":
    main()
