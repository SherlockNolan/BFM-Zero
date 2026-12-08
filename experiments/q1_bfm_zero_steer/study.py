"""Select Q1 steering rewards and latent schedules using paired simulator rollouts."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup.simulation import G1Simulation
from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_steer import evaluate as base
from experiments.q1_bfm_zero_steer.reward import SteeringLatents, unit_direction

from .scheduler import Schedule, project
from .shaped_reward import CANDIDATES, PARAMETERS, infer_latents

SPEEDS = np.array([0, .2, .3, .4, .55, .7, .85, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.2, 2.5, 3., 4., 5.])
CAL_SEEDS = (81331, 81332)
DEV_SEEDS = (29180, 29181, 29182)
TEST_SEEDS = (94271, 94272, 94273, 94274)


def fixed_cases(speeds, angles, seeds):
    return [(seed, ((5.0, float(speed), angle),))
            for speed in speeds for angle in (angles if speed else [0]) for seed in seeds]


def command_cases(holdout):
    if not holdout:
        seeds = DEV_SEEDS
        fixed = fixed_cases([0, .3, .7, 1.0, 1.5, 1.9, 2.15], [-135, -45, 45, 135], seeds)
        profiles = (
            ((2, 0, 0), (4, .55, 0), (6.5, 1.5, 0), (8.5, 0, 0)),
            ((2, .7, 0), (4.5, 1.5, 90), (7, 1.5, -90)),
            ((2, 1.85, 0), (4.5, .7, 135), (7, 0, 135)),
        )
    else:
        seeds = TEST_SEEDS
        fixed = fixed_cases([0, .35, .65, .95, 1.35, 1.65, 1.95, 2.25], [-120, -30, 60, 150], seeds)
        profiles = (
            ((1.5, 0, 0), (3.5, .65, 30), (6.0, 1.65, 70), (8, 0, 70)),
            ((2.5, 1.35, 0), (5, 1.65, 120), (7.5, 1.35, -60)),
            ((2.5, 1.95, 0), (4.5, .95, -135), (7, 0, -135)),
            ((2, .35, 60), (4, .95, 60), (6, .65, -30), (8, .35, -30)),
        )
    return fixed, [(seed, profile) for profile in profiles for seed in seeds]


def rollout(model, control, actor, schedule, cases, cfg):
    dt = cfg["control_dt"]
    count, steps = len(cases), max(round(profile[-1][0] / dt) for _, profile in cases)
    envs = [G1Simulation(model, control, cfg) for _ in cases]
    controllers = [schedule.controller(dt) for _ in cases]
    speeds, angles = np.zeros((count, steps)), np.zeros((count, steps))
    valid, fell = np.zeros_like(speeds, dtype=bool), np.zeros_like(speeds, dtype=bool)
    for i, (seed, profile) in enumerate(cases):
        origin = np.rad2deg(base.reset(envs[i], seed, cfg))
        start = 0
        for seconds, speed, angle in profile:
            end = round(seconds / dt)
            speeds[i, start:end], angles[i, start:end], valid[i, start:end] = speed, angle + origin, True
            start = end
    direction = unit_direction(angles)
    qpos = np.zeros((count, steps, model.nq), dtype=np.float32)
    qvel = np.zeros((count, steps, model.nv), dtype=np.float32)
    down = np.zeros(count, dtype=int)
    dead = np.zeros(count, dtype=bool)
    maximum_down = round(cfg["fall_hold_s"] / dt)
    last_position = np.stack([env.data.qpos.copy() for env in envs])
    for step in range(steps):
        qpos[:, step] = last_position
        fell[:, step] = dead
        ids = np.flatnonzero(valid[:, step] & ~dead)
        if not len(ids):
            continue
        obs = []
        for i in ids:
            data = envs[i].data
            progress = float(data.qvel[:2] @ direction[i, step])
            z = controllers[i].latent(speeds[i, step], angles[i, step], np.rad2deg(base.heading(data)), progress)
            obs.append(envs[i].policy_input(z))
        actions = actor(np.concatenate(obs))
        if not np.isfinite(actions).all():
            raise RuntimeError(f"Nonfinite Q1 actor output at step {step}")
        for i, action in zip(ids, actions):
            env = envs[i]
            pose = env.step(action)
            if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
                dead[i] = fell[i, step] = True
                continue
            last_position[i] = env.data.qpos
            qpos[i, step], qvel[i, step] = env.data.qpos, env.data.qvel
            low = pose.pelvis_height < cfg["fall_height_m"] or pose.torso_up < cfg["fall_torso_up"]
            down[i] = down[i] + 1 if low else 0
            dead[i] = fell[i, step] = down[i] >= maximum_down
    return dict(qpos=qpos, qvel=qvel, direction=direction, speed=speeds, valid=valid, fallen=fell)


def metrics(v, direction, speed, fell, fell_any):
    norm = np.linalg.norm(v, axis=-1)
    progress = np.sum(v * direction, axis=-1)
    rmse = float(np.sqrt(np.mean(np.sum((v - speed * direction) ** 2, axis=-1))))
    moving = (norm >= max(.10, .25 * speed)) & ~fell if speed else np.zeros(len(v), dtype=bool)
    angles = np.rad2deg(np.arccos(np.clip(progress[moving] / norm[moving], -1, 1)))
    stall = float(np.mean(progress < .5 * speed)) if speed else 0.0
    return {
        "target_speed_m_s": speed, "mean_speed_m_s": float(norm.mean()),
        "speed_mae_m_s": float(np.abs(norm - speed).mean()), "velocity_rmse_m_s": rmse,
        "progress_m_s": float(progress.mean()), "stall_fraction": stall,
        "direction_mae_deg": float(angles.mean()) if len(angles) else None,
        "direction_coverage": float(moving.mean()) if speed else None, "fell": int(fell_any),
        "fall_fraction": float(fell.mean()), "loss": rmse / (.4 + speed) + .35 * stall + .9 * float(fell_any),
    }


def summarize(rows):
    fields = ["mean_speed_m_s", "speed_mae_m_s", "velocity_rmse_m_s", "progress_m_s", "stall_fraction",
              "direction_mae_deg", "direction_coverage", "fall_fraction", "loss"]
    out = {"segments": len(rows), "falls": sum(row["fell"] for row in rows),
           "episodes": len({row["episode"] for row in rows}),
           "fall_episodes": len({row["episode"] for row in rows if row["fell"]})}
    for key in fields:
        values = [row[key] for row in rows if row[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return out


def evaluate(model, control, actor, schedule, cases, cfg, dynamic=False):
    dt = cfg["control_dt"]
    traces, rows = [], []
    for offset in range(0, len(cases), 64):
        batch = cases[offset:offset + 64]
        trace = rollout(model, control, actor, schedule, batch, cfg)
        traces.append(trace)
        for i, (seed, profile) in enumerate(batch):
            start = 0
            for seg, (seconds, speed, angle) in enumerate(profile):
                end = round(seconds / dt)
                window = slice(start + round((.4 if dynamic else 1.5) / dt), end)
                fell = trace["fallen"][i]
                row = metrics(trace["qvel"][i, window, :2], trace["direction"][i, window],
                              speed, fell[window], fell[start:end].any())
                row.update(seed=seed, episode=offset+i, segment=seg, world_offset_deg=angle)
                rows.append(row)
                start = end
    return rows, {key: np.concatenate([t[key] for t in traces]) for key in traces[0]}


def save_result(out, name, rows, trace=None):
    with (out / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = summarize(rows)
    if trace is not None:
        np.savez_compressed(out / f"{name}.npz", **trace)
    print(f"{name} loss={result['loss']:.3f} falls={result['fall_episodes']}/{result['episodes']} "
          f"speed_mae={result['speed_mae_m_s']:.3f} dir={result['direction_mae_deg']} "
          f"coverage={result['direction_coverage']}", flush=True)
    return result


def calibrate(tables, histories, dt, names, tag):
    """Choose one source prompt per speed using all calibration bearings."""
    targets = SPEEDS[SPEEDS <= 2.5]
    start = round(1.5 / dt)
    entries = []
    for name in names:
        trace = histories[name]
        for s in targets[1:]:
            pick = np.isclose(trace["speed"][:, 0], s)
            entries.append((name, s, trace["qvel"][pick, start:, :2], trace["direction"][pick, start:],
                            trace["fallen"][pick, start:], trace["fallen"][pick].any(axis=-1)))
    output = [tables[names[0]].latents[0]]
    mapping = [{"target_m_s": 0., "reward": names[0], "prompt_m_s": 0.}]
    for desired in targets[1:]:
        def cost(entry):
            _, source_speed, vs, ds, bad, falls = entry
            scores = [metrics(v, d, desired, f, flag)["loss"] for v, d, f, flag in zip(vs, ds, bad, falls)]
            return float(np.mean(scores)) + 0.025 * abs(source_speed - desired)

        name, s, *_ = min(entries, key=cost)
        output.append(tables[name].latents[np.flatnonzero(np.isclose(tables[name].speeds, s))[0]])
        mapping.append({"target_m_s": float(desired), "reward": name, "prompt_m_s": float(s)})
    return Schedule(tag, SteeringLatents(targets, output), acceleration=2.4, latent_tau=.12), mapping


def pack(out, schedule, mapping=None):
    np.savez_compressed(out / f"{schedule.name}_latent.npz", speeds_m_s=schedule.table.speeds,
                        latents=schedule.table.latents)
    spec = {key: getattr(schedule, key) for key in ("name", "acceleration", "bearing_rate", "latent_tau", "feedback_gain")}
    spec["maximum_prompt_m_s"] = float(schedule.table.speeds[-1])
    if mapping is not None:
        spec["mapping"] = mapping
    write_json(out / f"{schedule.name}_schedule.json", spec)


def read_schedule(out, name):
    spec = json.loads((out / f"{name}_schedule.json").read_text())
    with np.load(out / f"{name}_latent.npz") as archive:
        table = SteeringLatents(archive["speeds_m_s"], archive["latents"])
    return Schedule(name, table, **{key: spec[key] for key in ("acceleration", "bearing_rate", "latent_tau", "feedback_gain")})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def assess(out, sim, control, actor, schedule, cfg, split):
    static, dynamic = command_cases(split == "held_out")
    result = {}
    for kind, cases in (("static", static), ("changes", dynamic)):
        name = f"{split}_{kind}_{schedule.name}"
        rows, trace = evaluate(sim, control, actor, schedule, cases, cfg, dynamic=kind == "changes")
        if split == "development":
            # Exact contiguous qpos/qvel from one matched seed per command.
            ix = [i for i, (seed, _) in enumerate(cases) if seed == DEV_SEEDS[0]]
            trace = {k: v[ix] for k, v in trace.items()}
        result[kind] = save_result(out, name, rows, trace if split == "development" or kind == "changes" else None)
    result["selection_loss"] = .55*result["static"]["loss"] + .45*result["changes"]["loss"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu-batch"], default="cuda")
    parser.add_argument("--phase", choices=["screen", "validate", "holdout", "probe"], required=True)
    parser.add_argument("--winner", help="Schedule name for holdout or probe")
    parser.add_argument("--schedule-directory", type=Path, help="Published schedule bundle for probe")
    parser.add_argument("--speed", type=float, default=0.7, help="Requested probe speed in m/s")
    parser.add_argument("--direction", type=float, default=0.0, help="Probe world bearing offset at reset in degrees")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(base.CONFIG.read_text())
    control = yaml.safe_load((args.export / "deploy_policy.yaml").read_text())
    manifest = json.loads((args.export / "manifest.json").read_text())
    for name in ("actor.onnx", "deploy_policy.yaml", "successor_states.npz"):
        if base.sha256(args.export / name) != manifest["sha256"][name]:
            raise ValueError(f"Asset SHA-256 mismatch: {name}")
    model = base.load_model(args.scene, control, cfg)
    actor = Actor(args.export / "actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
    if args.phase == "probe":
        if args.schedule_directory is None or not np.isfinite([args.speed, args.direction]).all() or args.speed < 0:
            parser.error("probe requires --schedule-directory, a nonnegative speed and a finite direction")
        selection = json.loads((args.schedule_directory / "manifest.json").read_text())
        expected_actor = selection["actor_sha256"]
        if expected_actor != manifest["sha256"]["actor.onnx"]:
            raise ValueError("Selected schedule was inferred for a different actor")
        name = args.winner or selection["schedule"]
        schedule = read_schedule(args.schedule_directory, name)
        cases = fixed_cases([args.speed], [args.direction], TEST_SEEDS)
        rows, trace = evaluate(model, control, actor, schedule, cases, cfg)
        save_result(out, "probe_" + name, rows, trace)
    elif args.phase == "screen":
        start = time.monotonic()
        state, embeddings = base.replay_states(model, args.export)
        with np.load(args.export / "successor_states.npz") as samples:
            qvel = samples["qvel"]
        cases = fixed_cases(SPEEDS[SPEEDS <= 2.5], [0., 90., 180.], CAL_SEEDS)
        tables, histories, scores = {}, {}, {}
        for variant in CANDIDATES:
            table = infer_latents(state, embeddings, SPEEDS, 15, cfg["standing_height_m"], variant, qvel=qvel)
            schedule = Schedule(variant, table)
            tables[variant] = table
            rows, trace = evaluate(model, control, actor, schedule, cases, cfg)
            histories[variant] = {k: trace[k] for k in ("qvel", "direction", "speed", "fallen")}
            pack(out, schedule)
            scores[variant] = save_result(out, "cal_" + variant, rows)
        rank = sorted(scores, key=lambda name: scores[name]["loss"])
        for pool, label in [([rank[0]], "calibrated_single"), (rank, "calibrated_mix")]:
            result, mapping = calibrate(tables, histories, cfg["control_dt"], pool, label)
            pack(out, result, mapping)
        write_json(out / "screen.json", {
            "ranking": rank, "scores": scores, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "checkpoint": manifest["train_status"], "actor_sha256": manifest["sha256"]["actor.onnx"],
            "scene_sha256": base.sha256(args.scene), "source_export": str(args.export),
            "scene": str(args.scene), "parameters": PARAMETERS, "inference_provider": actor.session.get_providers()[0],
            "calibration_seeds": CAL_SEEDS, "seconds": time.monotonic() - start,
        })
    elif args.phase == "validate":
        rank = json.loads((out / "screen.json").read_text())["ranking"]
        names = list(dict.fromkeys(["tutorial", "vector", *rank[:3]]))
        schedules = [read_schedule(out, name) for name in names]
        tables = {s.name: s.table for s in schedules}
        for name in rank[:2]:
            schedule = Schedule(name + "_smooth", tables[name], acceleration=2.4, latent_tau=.12)
            pack(out, schedule)
            schedules.append(schedule)
        schedules.extend(read_schedule(out, name) for name in ("calibrated_single", "calibrated_mix"))
        t, v = tables["tutorial"], tables["vector"]
        hybrid_z = []
        for speed, low, high in zip(t.speeds, t.latents, v.latents):
            weight = np.clip((speed - .85) / .55, 0, 1)
            hybrid_z.append(np.stack([project((1-weight)*a+weight*b) for a,b in zip(low,high)]))
        blend = SteeringLatents(t.speeds, hybrid_z)
        new = (Schedule("hybrid_smooth", blend, acceleration=2.4, latent_tau=.12),
               Schedule("calibrated_feedback", schedules[-1].table, acceleration=2.4, latent_tau=.12, feedback_gain=.35))
        for schedule in new:
            pack(out, schedule)
            schedules.append(schedule)
        results = {s.name: assess(out, model, control, actor, s, cfg, "development") for s in schedules}
        rank = sorted(results, key=lambda name: results[name]["selection_loss"])
        write_json(out / "development.json", {"ranking": rank, "scores": results, "seeds": DEV_SEEDS})
    else:
        dev = json.loads((out / "development.json").read_text())
        winner = args.winner or dev["ranking"][0]
        best_reward = json.loads((out / "screen.json").read_text())["ranking"][0]
        names = list(dict.fromkeys([winner, best_reward, "tutorial", "vector"]))
        scores = {name: assess(out, model, control, actor, read_schedule(out, name), cfg, "held_out") for name in names}
        stress = fixed_cases([3, 4, 5], [0], TEST_SEEDS)
        for name in list(dict.fromkeys([winner, "tutorial", "vector"])):
            rows, _ = evaluate(model, control, actor, read_schedule(out, name), stress, cfg)
            save_result(out, "stress_" + name, rows)
        write_json(out / "holdout.json", {"winner": winner, "scores": scores, "seeds": TEST_SEEDS})


if __name__ == "__main__":
    main()
