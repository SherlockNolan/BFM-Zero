"""Run matched-speed, closed-loop gait comparisons with a frozen Q1 actor."""

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from experiments.g1_bfm_zero_getup.simulation import G1Simulation
from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_steer import evaluate as base
from experiments.q1_bfm_zero_steer.face_control import TurnLatents
from experiments.q1_bfm_zero_steer.forward_study import Candidate
from experiments.q1_bfm_zero_steer.reward import project_z, unit_direction
from experiments.q1_bfm_zero_steer.study import read_schedule, write_json

from .gait import WARMUP_S, aggregate, feasible, gait_distance, gait_metrics, reference_features
from .references import BackwardObservation, RunClip, build_clips, make_encoder, verify_backward


DEV_SEEDS = (46871, 46872)
TEST_SEEDS = (46921, 46922, 46923, 46924)
SPEED_TARGET = 1.90
SPEED_TOLERANCE = .18
HORIZON_S = 8.
VIEW_TRACKS = ("current", "reference_bfm", "smp_forward", "raw_reference")


class SmpActor:
    """RSL-RL inference validated by the exporter against the native model."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as bank:
            self.weights = [(bank[f"mlp.{i}.weight"].T, bank[f"mlp.{i}.bias"]) for i in range(0, 8, 2)]
            self.mean = bank["mean"]
            self.denominator = bank["std"] + np.float32(bank["eps"].item())
            np.testing.assert_allclose(self(bank["test_obs"]), bank["test_action"], rtol=3e-4, atol=4e-5)

    def __call__(self, obs):
        hidden = (obs - self.mean) / self.denominator
        for i, (weight, bias) in enumerate(self.weights):
            hidden = hidden @ weight + bias
            if i < len(self.weights) - 1:
                negative = hidden < 0
                hidden[negative] = np.expm1(hidden[negative])
        return hidden


def smp_control_config(bfm_control, saved):
    if bfm_control["policy_joint_names"] != saved["joint_names"]:
        raise ValueError("BFM and SMP action joint indices differ")
    return {
        **bfm_control, "action_rescale": 1., "action_limit": np.inf, "clip_position_target": False,
        "action_scale": dict.fromkeys(saved["joint_names"], saved["action_scale"]),
        "joint_kp": saved["joint_kp"], "joint_kd": saved["joint_kd"], "torque_limits": saved["effort_limits"],
        "observation": {"policy": {
            "base_ang_vel": {"scale": 1.}, "dof_pos_minus_default": {"default_pos": saved["default_joint_pos"]},
        }},
    }


def smp_observation(sim, command_speed, pelvis_rotation, heading_rad):
    local_travel = unit_direction(-np.rad2deg(heading_rad))
    data = sim.data
    return np.concatenate((
        data.qvel[:3] @ pelvis_rotation, data.qvel[3:6], -pelvis_rotation[2, :],
        data.qpos[sim.qidx] - sim.home, data.qvel[sim.vidx], sim.last_action,
        local_travel, [command_speed], local_travel,
    )).astype(np.float32)


@dataclass(frozen=True)
class Setup:
    name: str
    method: str
    command_speed: float
    clip: RunClip | None = None
    reset_clip: RunClip | None = None
    blend: float = 0.0

    def metadata(self):
        return dict(name=self.name, method=self.method, command_speed_m_s=self.command_speed, reference_blend=self.blend,
                    reference=self.clip.specs() if self.clip else None,
                    initialization=self.reset_clip.specs() if self.reset_clip else "standing")


class RunExperiment:
    def __init__(self, args, inputs, metadata, selected):
        self.cfg = yaml.safe_load(base.CONFIG.read_text())
        export = Path(metadata["source_export"])
        bundle = Path(metadata["schedule_directory"])
        source = json.loads((export/"manifest.json").read_text())
        schedule_source = json.loads((bundle/"manifest.json").read_text())
        if metadata["actor_sha256"] != source["sha256"]["actor.onnx"]:
            raise ValueError("The selected actor differs from the BFM export")
        for path, expected in (
            (Path(metadata["scene"]), metadata["scene_sha256"]),
            *((export/name, source["sha256"][name])
              for name in ("actor.onnx", "backward.onnx", "deploy_policy.yaml", "successor_states.npz")),
            *((bundle/name, schedule_source["sha256"][name])
              for name in ("calibrated_mix_latent.npz", "calibrated_mix_schedule.json")),
        ):
            if base.sha256(path) != expected:
                raise ValueError(f"SHA-256 mismatch {path}")
        self.control = yaml.safe_load((export/"deploy_policy.yaml").read_text())
        self.smp_control = smp_control_config(self.control, inputs["smp"])
        if self.control["policy_joint_names"] != inputs["reference"]["joint_names"]:
            raise ValueError("Retargeted Q1 motions and the actor use different joint indices")
        self.model = base.load_model(metadata["scene"], self.control, self.cfg)
        self.dt, self.physics_dt = self.cfg["control_dt"], self.cfg["physics_dt"]
        self.actor = Actor(export/"actor.onnx", args.device, obs_dim=616, action_dim=22, gpu_memory_limit_mb=768)
        self.smp_actor = SmpActor(args.inputs/"smp_actor.npz")
        self.schedule = read_schedule(bundle, "calibrated_mix")
        self.candidate = Candidate(selected["reward"], selected["scheduler"], tuple(selected["pace"]),
                                   selected["governor"], selected["stationary_original"])
        with np.load(args.baseline/"latent_tables.npz", allow_pickle=False) as bank:
            self.turns = TurnLatents(bank["speeds_m_s"], bank[self.candidate.reward])
            self.stationary = TurnLatents(bank["original_speeds_m_s"], bank["original"])
        encoder = make_encoder(export/"backward.onnx")
        observations = BackwardObservation(self.model, self.control, inputs["reference"]["body_names"])
        self.parity = verify_backward(encoder, observations, export/"successor_states.npz")
        self.clips = build_clips(args.inputs/"motions.npz", inputs["reference"], observations, encoder,
                                 args.target, self.dt)
        self.batch_size = args.batch_size
        self.stand_z = self.schedule.table.latent(0, 0)

    def reset(self, sim, setup, seed):
        base.reset(sim, seed, self.cfg)
        qpos = sim.data.qpos.copy()
        qpos[3:7] = (1., 0., 0., 0.)
        qvel = None
        if setup.reset_clip is not None:
            clip = setup.reset_clip
            qpos = clip.qpos[0].copy()
            qpos[7:] += np.random.default_rng(seed).uniform(-.012, .012, 22)
            qvel = clip.qvel[0].copy()
        qpos[sim.qidx] = np.clip(qpos[sim.qidx], *sim.position_limits)
        sim.reset(qpos, qvel)
        min_contact = min((c.dist for c in sim.data.contact if sim.floor in c.geom), default=0.)
        if min_contact < -.002:
            qpos[2] += -min_contact + .0005
            sim.reset(qpos, qvel)

    def reference_prompt(self, setup, step, phase, sim):
        clip = setup.clip
        elapsed = step*self.dt
        if setup.method == "sequence":
            # Advance by the clip cadence and permit a small phase correction
            # against the real hips/knees. Keep the correction local to one step.
            frames = len(clip.qpos)
            predicted = (phase + 1) % frames if step else 0
            phases = (predicted + np.arange(-2, 3)) % frames
            joint_ix = np.array([7, 10, 13, 16])
            e = clip.qpos[phases[:, None], joint_ix] - sim.data.qpos[joint_ix]
            offsets = np.arange(-2, 3)
            distance = np.sum(e**2, axis=1) + .04 * offsets**2
            phase = int(phases[distance.argmin()])
            target = clip.phase_z[10][phase]
        else:
            target = clip.fixed_z
        if setup.reset_clip is None and elapsed < .3:
            fraction = elapsed / .3
            target = project_z((1 - fraction)*self.stand_z + fraction*target)
        return target, phase

    def simulate_batch(self, setups, seeds, horizon):
        sims, controllers, records = [], [], []
        steps = round(horizon / self.dt)
        hold = round(self.cfg["fall_hold_s"] / self.dt)
        for setup, seed in zip(setups, seeds, strict=True):
            control = self.smp_control if setup.method == "smp" else self.control
            sim = G1Simulation(self.model, control, self.cfg)
            self.reset(sim, setup, seed)
            record = dict(qpos=[sim.data.qpos.copy()], qvel=[sim.data.qvel.copy()], loads=[],
                          foot_speed=[], fell=False, substeps=sim.substeps)
            sim.substep_observer = lambda sim, record=record: record["loads"].append(sim._ground_load()[:3])
            sims.append(sim)
            records.append(record)
            controllers.append(self.candidate.controller(
                self.schedule, self.turns, self.dt, self.candidate.scheduler, stationary_table=self.stationary,
            ) if setup.method == "current" or setup.blend > 0 else None)
        down = np.zeros(len(setups), dtype=int)
        phases = np.zeros(len(setups), dtype=int)
        for step in range(steps):
            idx_bfm, obs_bfm, idx_smp, obs_smp = [], [], [], []
            for i, (setup, sim, record) in enumerate(zip(setups, sims, records, strict=True)):
                if record["fell"]:
                    continue
                data = sim.data
                rotation = data.xmat[sim.pelvis].reshape(3, 3)
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                if setup.method == "smp":
                    idx_smp.append(i)
                    obs_smp.append(smp_observation(sim, setup.command_speed, rotation, yaw))
                    continue
                if setup.method == "current" or setup.blend > 0:
                    yaw_rate = float(rotation[2, 1:] @ data.qvel[4:6]) / max(float(np.square(rotation[:2, 0]).sum()), 1.e-6)
                    z = controllers[i].latent(setup.command_speed, 0., 0., np.rad2deg(yaw), data.qvel[:2],
                                               yaw_rate=yaw_rate)
                if setup.method != "current":
                    ref_z, phases[i] = self.reference_prompt(setup, step, phases[i], sim)
                    if setup.blend:
                        weight = setup.blend * float(np.clip(step*self.dt/.7, 0, 1))
                        z = project_z((1 - weight)*z + weight*ref_z)
                    else:
                        z = ref_z
                idx_bfm.append(i)
                obs_bfm.append(sim.policy_input(z))
            actions = []
            if idx_bfm:
                actions.extend(zip(idx_bfm, self.actor(np.concatenate(obs_bfm)), strict=True))
            if idx_smp:
                actions.extend(zip(idx_smp, self.smp_actor(np.stack(obs_smp)), strict=True))
            if not actions:
                break
            for i, action in actions:
                if not np.isfinite(action).all():
                    raise RuntimeError(f"Nonfinite policy output for {setups[i].name}")
                sim, record = sims[i], records[i]
                posture = sim.step(action)
                if not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all():
                    raise RuntimeError(f"Nonfinite MuJoCo state for {setups[i].name}")
                record["qpos"].append(sim.data.qpos.copy())
                record["qvel"].append(sim.data.qvel.copy())
                record["foot_speed"].append(posture.foot_speed)
                low = posture.pelvis_height < self.cfg["fall_height_m"] or posture.torso_up < self.cfg["fall_torso_up"]
                down[i] = down[i] + 1 if low else 0
                record["fell"] = down[i] >= hold
        return [{**record, **{key: np.asarray(record[key]) for key in ("qpos", "qvel", "loads", "foot_speed")}}
                for record in records]

    def run(self, setups, seeds, horizon, target, *, keep_traces=False):
        cases = list(product(setups, seeds))
        by_name = {setup.name: [] for setup in setups}
        traces = {}
        for offset in range(0, len(cases), self.batch_size):
            block = cases[offset:offset + self.batch_size]
            batch, batch_seeds = zip(*block, strict=True)
            records = self.simulate_batch(batch, batch_seeds, horizon)
            for (setup, seed), record in zip(block, records, strict=True):
                row = gait_metrics(record, self.dt, self.physics_dt, target)
                by_name[setup.name].append(row)
                if keep_traces:
                    traces[setup.name, seed] = record
            print(f"Recorded {min(offset + len(block),len(cases))}/{len(cases)} rollouts", flush=True)
        means = {name: aggregate(rows) for name, rows in by_name.items()}
        return means, by_name, traces


def speed_key(data, target, tolerance):
    return (
        data["episodes"] - data["survived"], not feasible(data, target, tolerance),
        abs(data["along_m_s"] - target) + .25*abs(data["cross_m_s"]) + .01*data["world_face_mae_deg"],
    )


def choose_reference(experiment, setups, target, tolerance):
    means, _, _ = experiment.run(setups, DEV_SEEDS, 6., target)
    results = {}
    for setup in setups:
        data = means[setup.name]
        reference = reference_features(setup.clip)
        matched = feasible(data, target, tolerance)
        style_distance = gait_distance(data, reference)
        results[setup.name] = dict(**setup.metadata(), **data, passes_speed_and_stability=matched,
                                   gait_distance=style_distance)

    def key(setup):
        data = results[setup.name]
        # Evaluate the motion only after clearing the average travel constraints.
        if data["passes_speed_and_stability"]:
            return (0, data["gait_distance"], bool(setup.reset_clip), data["avg_speed_error_m_s"])
        return (1, *speed_key(data, target, tolerance), data["gait_distance"])

    return sorted(setups, key=key)[0], results


def display_clip(clip, steps, dt, clip_seed):
    cycle = len(clip.qpos)
    index = np.arange(steps + 1)
    source = index % cycle
    qpos = clip.qpos[source].copy()
    qpos[:, :2] += (index // cycle)[:, None]*clip.cycle_displacement
    return {"qpos": qpos, "qvel": clip.qvel[source].copy(), "loads": np.empty((0, 3)), "fell": False,
            "seed": clip_seed, "substeps": None, "dt": dt}


def save_replays(output, traces, raw, steps):
    arrays = {}
    for i, name in enumerate(VIEW_TRACKS):
        runs = [traces[name, seed] if name != "raw_reference" else raw for seed in TEST_SEEDS]
        for field in ("qpos", "qvel"):
            values = [record[field] for record in runs]
            padded = [np.pad(value, ((0, steps + 1 - len(value)), (0, 0)), mode="edge") for value in values]
            arrays[f"{i}_{field}"] = np.asarray(padded, np.float32)
        contact, valid = [], []
        for record in runs:
            length = len(record["qpos"]) - 1
            valid.append(length)
            load = np.full((steps + 1, 3), np.nan, dtype=np.float32)
            if record["substeps"]:
                load[1:length + 1] = record["loads"].reshape(length, record["substeps"], 3).mean(axis=1)
            contact.append(load)
        arrays[f"{i}_loads"] = np.stack(contact)
        arrays[f"{i}_steps"] = np.asarray(valid)
        if i < 3:
            arrays[f"{i}_loads_physics"] = np.asarray([
                np.pad(record["loads"], ((0, steps*record["substeps"] - len(record["loads"])), (0, 0)),
                       constant_values=np.nan) for record in runs
            ], dtype=np.float32)
    np.savez_compressed(output/"rollouts.npz", **arrays)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output, summary):
    lines = [
        "# Q1 跑步对照", "",
        "在同一套修复后的 Q1 平地 MuJoCo 中比较冻结的 BFM-Zero 和 SMP Forward。",
        "SMP 使用原 checkpoint 的输入归一化、关节默认姿态、PD 参数和动作尺度。",
        "比较速度取 2–8 秒沿目标方向净位移除以时长。完整步态周期内的速度波动单独记录。",
        "",
        "| 方案 | 指令 m/s | 平均推进 m/s | 每秒落脚 | 每步推进 m | 双支撑 | 腾空 | 肩摆幅 ° | 存活 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in VIEW_TRACKS[:3]:
        r = summary["tracks"][name]
        stats = r["holdout"]
        lines.append(
            f"| `{name}` | {r['command_speed_m_s']:.2f} | {stats['along_m_s']:.3f} | {stats['cadence_hz']:.2f} | "
            f"{stats['advance_per_step_m']:.3f} | {stats['double_support_fraction']:.1%} | {stats['flight_fraction']:.1%} | "
            f"{stats['shoulder_rom_deg']:.1f} | {stats['survived']}/{stats['episodes']} |"
        )
    ref = summary["tracks"]["reference_bfm"]
    raw = summary["tracks"]["raw_reference"]
    lines.extend([
        "", f"参考驱动入选方式为 `{ref['method']}`，参考片段 `{ref['reference']['id']}`，"
        f"参考 latent 的混合权重为 {ref.get('reference_blend') or 1.:.0%}。",
        f"三个闭环方法采用相同初态协议 `{summary['initialization']}`。",
        f"原始重定向参考一圈 {raw['cycle_duration_s']:.2f} s，平均推进 {raw['comparison_speed_m_s']:.2f} m/s。",
        "参考回放是运动学轨迹，接触和受力统计来自三个物理回合。",
        "", f"三个闭环实速跨度 {summary['held_out_speed_spread_m_s']:.3f} m/s，"
        f"平均速度匹配状态为{ '通过' if summary['all_tracks_speed_matched'] else '未通过' }。",
        "", "[完整汇总](summary.json) · [留出结果](holdout.csv) · [SMP 和当前指令校准](calibration.csv) · "
        "[参考候选结果](reference_screen.json) · [回放](rollouts.npz)", "",
    ])
    if summary.get("pure_reference_screen"):
        source = os.path.relpath(summary["pure_reference_screen"], output)
        lines += [
            "第一轮尝试纯参考。本轮用同一 actor 比较参考与现有行进 latent 的组合。模型参数保持冻结。", "",
            f"[纯参考对照]({source}/report.md)", "",
        ]
    (output/"report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu-batch"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target", type=float, default=SPEED_TARGET)
    parser.add_argument("--tolerance", type=float, default=SPEED_TOLERANCE)
    parser.add_argument("--pure-reference-screen", type=Path, help="Compare mixed latents after the pure reference run")
    args = parser.parse_args()
    if args.batch_size < 1 or not (.5 <= args.target <= 3.) or not (.025 <= args.tolerance <= .5):
        parser.error("Expected a positive batch size and a useful matched speed band")
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((args.inputs/"inputs.json").read_text())
    metadata = json.loads((args.baseline/"metadata.json").read_text())
    baseline = json.loads((args.baseline/"metrics/summary.json").read_text())
    experiment = RunExperiment(args, inputs, metadata, baseline["holdout"][baseline["winner"]])
    print(f"Reference kinematic parity {experiment.parity}, {len(experiment.clips)} candidate cycles", flush=True)

    if args.pure_reference_screen:
        first = json.loads((args.pure_reference_screen/"summary.json").read_text())
        if (first["scene_sha256"], first["bfm_actor_sha256"]) != (metadata["scene_sha256"], metadata["actor_sha256"]):
            raise ValueError("Mixed and pure references must use the same actor and scene")
        options = sorted(experiment.clips, key=lambda clip: abs(clip.specs()["comparison_speed_m_s"]-args.target))[:8]
        setups = [
            Setup(f"{clip.id}:{mode}:blend-{weight:.2f}", mode, args.target, clip, blend=weight)
            for clip, mode, weight in product(options, ("fixed", "sequence"), (.15, .28, .42, .56))
        ]
    else:
        setups = [
            Setup(f"{clip.id}:{mode}:{'moving_reset' if moving else 'stand_reset'}", mode, args.target,
                  clip, clip if moving else None)
            for clip, mode, moving in product(experiment.clips, ("fixed", "sequence"), (False, True))
        ]
    ref_setup, ranked = choose_reference(experiment, setups, args.target, args.tolerance)
    write_json(args.output/"reference_screen.json", ranked)
    print(f"Selected reference {ref_setup.name}, measured {ranked[ref_setup.name]['along_m_s']:.3f} m/s", flush=True)

    shared_reset = ref_setup.reset_clip
    query_speeds = {
        "current": (1.15, 1.35, 1.55, 1.75, 1.90, 2.05, 2.20, 2.40),
        "smp": (2.05, 2.25, 2.45, 2.65, 2.85, 3.05, 3.30, 3.60, 4.0, 4.5, 5.0),
    }
    queries = [Setup(f"{mode}:{speed:.2f}", mode, speed, reset_clip=shared_reset)
               for mode, speeds in query_speeds.items() for speed in speeds]
    calibration, _, _ = experiment.run(queries, DEV_SEEDS, 6., args.target)
    write_rows(args.output/"calibration.csv", [dict(**q.metadata(), **calibration[q.name]) for q in queries])
    current, smp = (
        min((q for q in queries if q.method == m), key=lambda q: speed_key(calibration[q.name], args.target, args.tolerance))
        for m in ("current", "smp")
    )
    final = [replace(case, name=label) for case, label in zip((current, ref_setup, smp), VIEW_TRACKS[:3], strict=True)]
    means, rows, traces = experiment.run(final, TEST_SEEDS, HORIZON_S, args.target, keep_traces=True)
    write_rows(args.output/"holdout.csv", [
        {"controller": name, "seed": seed, **row}
        for name in rows for seed, row in zip(TEST_SEEDS, rows[name], strict=True)
    ])
    tracks = {
        setup.name: {**setup.metadata(), "holdout": means[setup.name],
                     "speed_and_stability": feasible(means[setup.name], args.target, args.tolerance)}
        for setup in final
    }
    chosen_clip = ref_setup.clip
    tracks["raw_reference"] = {**chosen_clip.specs(), **reference_features(chosen_clip)}
    speeds = [means[name]["along_m_s"] for name in means]
    difference = max(speeds) - min(speeds)
    all_matched = all(entry["speed_and_stability"] for key, entry in tracks.items() if key != "raw_reference")
    summary = {
        "tracks": tracks, "order": VIEW_TRACKS, "target_m_s": args.target, "tolerance_m_s": args.tolerance,
        "all_tracks_speed_matched": all_matched and difference <= args.tolerance,
        "held_out_speed_spread_m_s": difference, "horizon_s": HORIZON_S, "warmup_s": WARMUP_S,
        "dt": experiment.dt, "physics_dt": experiment.physics_dt, "development_seeds": DEV_SEEDS,
        "holdout_seeds": TEST_SEEDS, "initialization": "reference_phase" if shared_reset else "standing",
        "backward_encoder_parity": experiment.parity, "baseline": str(args.baseline.resolve()),
        "source_scene": metadata["scene"], "scene_sha256": metadata["scene_sha256"],
        "bfm_actor_sha256": metadata["actor_sha256"], "smp_checkpoint": inputs["smp"]["checkpoint"],
        "reference_dataset": inputs["reference"]["dataset"], "bfm_provider": experiment.actor.session.get_providers()[0],
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": time.monotonic() - start,
        "pure_reference_screen": str(args.pure_reference_screen.resolve()) if args.pure_reference_screen else None,
    }
    steps = round(HORIZON_S/experiment.dt)
    raw = display_clip(chosen_clip, steps, experiment.dt, TEST_SEEDS[0])
    save_replays(args.output, traces, raw, steps)
    write_json(args.output/"summary.json", summary)
    report(args.output, summary)
    print(f"Completed: {args.output/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
