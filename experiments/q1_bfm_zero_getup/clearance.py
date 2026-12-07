"""Tune a frozen Q1 BFM-Zero get-up prompt for foot clearance."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from ..g1_bfm_zero_getup.evaluate import project_z
from ..g1_bfm_zero_getup_shaping.evaluate import load_config, read_prompts, save_prompts
from .prompts import CONFIG as GETUP_CONFIG, build


CONFIG = Path(__file__).resolve().parent / "configs/clearance.yaml"
CONTROL_METHODS = ("getup_reward", "getup_reward_linear", "shaped_getup")
ORIENTATIONS = ("prone", "supine", "left_side", "right_side")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def replay_foot_separation(obs, collision_manifest):
    """Signed separating-axis distance for the two shoes in replay states."""
    pos = obs[:, 1:70].reshape(-1, 23, 3)[:, [5, 11]]
    rot = obs[:, 70:214].reshape(-1, 24, 6)[:, [6, 12]]
    x, z = rot[..., :3], rot[..., 3:]
    axes = np.stack((x, np.cross(z, x), z), axis=2)
    boxes = [collision_manifest["links"]["add"][foot][0] for foot in FEET]
    half = 0.5 * np.asarray([box["size_m"] for box in boxes])
    centers = pos + np.einsum("nfad,fa->nfd", axes, [box["center_m"] for box in boxes])
    l, r = axes[:, 0], axes[:, 1]
    cross = np.cross(l[:, :, None, :], r[:, None, :, :]).reshape(-1, 9, 3)
    candidates = np.concatenate((l, r, cross), axis=1)
    norm = np.linalg.norm(candidates, axis=-1)
    distance = np.abs(np.einsum("nkd,nd->nk", candidates, centers[:, 0] - centers[:, 1]))
    distance -= np.abs(np.einsum("nkd,nad->nka", candidates, l)) @ half[0]
    distance -= np.abs(np.einsum("nkd,nad->nka", candidates, r)) @ half[1]
    return np.divide(distance, norm, out=np.full_like(distance, -np.inf), where=norm > 1e-7).max(axis=1)


def with_orientation(prompts, name, target, prompt):
    prompts[name] = prompts["shaped_getup"]
    for orientation in ORIENTATIONS:
        prompts[f"{name}:{orientation}"] = prompt if orientation == target else prompts[f"shaped_getup:{orientation}"]


def blend(a, b, fraction):
    return project_z((1 - fraction) * a + fraction * b)


def candidates(args, cfg):
    source = read_prompts(args.base)
    current = source["shaped_getup:supine"]
    soft_stand = source["getup_reward"].stand
    linear_stand = source["getup_reward_linear"].stand
    variants = {}
    for seconds in (0.32, 0.50, 0.65):
        variants[f"short_low_{seconds:g}s"] = replace(current, switch_seconds=seconds)
    variants["transfer_only"] = replace(current, early=None, switch_seconds=0)
    for fraction in (0.25, 0.50, 0.75):
        variants[f"low_stand_mix_{fraction:g}"] = replace(current, early=blend(current.early, soft_stand, fraction))
    variants["low_linear_mix"] = replace(current, early=blend(current.early, linear_stand, 0.50))
    variants["transfer_stand_mix"] = replace(current, middle=blend(current.middle, soft_stand, 0.50))
    variants["both_stand_mix"] = replace(
        current, early=blend(current.early, soft_stand, 0.50), middle=blend(current.middle, soft_stand, 0.50),
    )

    with np.load(args.assets / "successor_states.npz") as replay:
        gap = replay_foot_separation(replay["privileged"], json.loads(args.collision_manifest.read_text()))
    getup_config = load_config(GETUP_CONFIG)
    for margin in cfg["replay_margins_m"]:
        for weight in cfg["replay_penalty_weights"]:
            cost = np.square(np.maximum(margin - gap, 0) / 0.02)
            modified = build(args.assets, getup_config, support_weight=np.exp(-weight * cost))
            tag = f"{1000*margin:g}mm_{weight:g}"
            pose = modified["hand_low_to_0.3m"]
            variants[f"gap_{tag}"] = replace(current, early=pose.early, middle=pose.middle)
            if weight == max(cfg["replay_penalty_weights"]):
                variants[f"gap_low_{tag}"] = replace(current, early=pose.early)
                variants[f"gap_short_{tag}"] = replace(current, early=pose.early, middle=pose.middle, switch_seconds=0.50)
    for name, prompt in variants.items():
        with_orientation(source, name, "supine", prompt)
    save_prompts(args.output, source)
    print(f"{len(variants)} perturbed schedules plus {len(CONTROL_METHODS)} controls", flush=True)


class FootContact:
    def __init__(self, sim, margin, force_threshold):
        self.boxes = [sim.model.geom(f"{f}_shoe_shell_col").id for f in FEET]
        self.body_by_geom = sim.model.geom_bodyid
        self.left, self.right = sim.feet
        self.margin = margin
        self.threshold = force_threshold
        self.dt = sim.model.opt.timestep
        self.force = np.zeros(6)
        self.force_peak = self.force_integral = self.clearance_cost = 0.0
        self.steps = self.contact_steps = self.close_steps = self.penetration_steps = 0
        self.min_gap = 0.12

    def __call__(self, sim):
        data = sim.data
        gap = mj.mj_geomDistance(sim.model, data, *self.boxes, 0.12, None)
        self.steps += 1
        self.close_steps += gap < self.margin
        self.penetration_steps += gap < -0.002
        self.min_gap = min(self.min_gap, gap)
        self.clearance_cost += self.dt * min(max((self.margin - gap) / self.margin, 0.0) ** 2, 9.0)
        load = 0.0
        for i, contact in enumerate(data.contact):
            g1, g2 = contact.geom1, contact.geom2
            b1, b2 = self.body_by_geom[g1], self.body_by_geom[g2]
            if contact.efc_address >= 0 and min(b1, b2) == self.left and max(b1, b2) == self.right:
                mj.mj_contactForce(sim.model, data, i, self.force)
                load += max(float(self.force[0]), 0.0)
        self.contact_steps += load >= self.threshold
        self.force_peak = max(self.force_peak, load)
        self.force_integral += self.dt * load / sim.body_weight

    def result(self):
        return {
            "foot_contact_steps": self.contact_steps, "physical_steps": self.steps,
            "foot_close_steps": self.close_steps, "foot_penetration_steps": self.penetration_steps,
            "foot_contact_s": self.dt * self.contact_steps, "foot_force_peak_n": self.force_peak,
            "foot_force_integral_bw_s": self.force_integral,
            "minimum_gap_mm": 1000 * self.min_gap, "clearance_cost": self.clearance_cost,
            "contact_cost": self.dt * self.contact_steps + self.force_integral,
        }


def evaluate(args, cfg, *, pose="supine", make_meter=None):
    from getup.evaluation.bfm_zero_terrain import World, rollout_batch

    world = World(args, provider="cpu-batch")
    methods = args.methods or [name for name in world.prompts if ":" not in name]
    args.output.mkdir(parents=True)
    with (args.output / "episodes.csv").open("w", newline="") as file:
        writer = None
        for terrain in args.terrains:
            levels = cfg["calibration"][terrain] if args.split == "calibration" else cfg["holdout_levels"]
            for level in levels:
                indices = world.bank.indices(terrain, level, pose)
                # Keep each policy in its own inference batch so changes to
                # a comparison's method list cannot change its batch layout.
                for method in methods:
                    episodes = [world.reset(index, method) for index in indices]
                    meters = []
                    for episode in episodes:
                        sim = episode.episode.sim
                        if make_meter is None:
                            meter = FootContact(sim, cfg["margin_m"], cfg["force_threshold_n"])
                        else:
                            meter = make_meter(episode, cfg)
                        sim.substep_observer = meter
                        meters.append(meter)
                    rows = rollout_batch(world, episodes, args.batch_size)
                    for row, meter in zip(rows, meters, strict=True):
                        row.update(meter.result())
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    file.flush()
                print(f"{terrain} level {level}: {len(indices) * len(methods)} rollouts", flush=True)
    (args.output / "metadata.json").write_text(json.dumps({
        "split": args.split, "pose": pose, "config": cfg, "methods": methods,
        **{k + "_sha256": hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
           for k in ("actor", "scene", "bank", "prompts")},
    }, indent=2) + "\n")


def calibration_groups(paths, cfg):
    groups = defaultdict(list)
    for f in paths:
        with f.open(newline="") as file:
            for row in csv.DictReader(file):
                groups[row["method"]].append(row)
    reference = sorted(int(r["case"]) for r in groups["shaped_getup"])
    if not reference or len(set(reference)) != len(reference) or any(
        sorted(int(r["case"]) for r in rows) != reference for rows in groups.values()
    ):
        raise ValueError("Selection requires the same distinct reset states for every candidate")

    counts = {
        k: (sum(r["no_headstand_success"] == "True" for r in rows),
            sum(r["narrow_success"] == "True" for r in rows))
        for k, rows in groups.items()
    }
    stood, narrow = counts["shaped_getup"]
    eligible = [k for k, (ok, compact) in counts.items() if k not in CONTROL_METHODS
                and ok >= stood - cfg["max_calibration_success_loss"]
                and compact >= narrow * cfg["min_narrow_fraction"]]
    eligible.append("shaped_getup")
    return groups, counts, eligible, reference


def select(args, cfg):
    prompts = read_prompts(args.base)
    groups, counts, eligible, reference = calibration_groups(args.episodes, cfg)
    stood, narrow = counts["shaped_getup"]
    picks = {}
    for name, weights in cfg["objectives"].items():
        def score(method):
            return np.mean([
                float(r["shaped_return"]) - weights["clearance"] * float(r["clearance_cost"])
                - weights["contact"] * float(r["contact_cost"])
                for r in groups[method]
            ])

        selected = max(eligible, key=score)
        picks[name] = {
            "source": selected, "mean_shaped_reward": float(score(selected)),
            "standing": counts[selected][0], "narrow": counts[selected][1],
            "reference_reward": float(score("shaped_getup")),
        }
        with_orientation(prompts, name, "supine", prompts[f"{selected}:supine"])
    args.output.with_suffix(".json").write_text(json.dumps({
        "selected": picks, "eligible": eligible, "calibration_cases": reference,
        "original": {"standing": stood, "narrow": narrow},
    }, indent=2) + "\n")
    save_prompts(args.output, prompts)
    print(json.dumps(picks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("build")
    prepare.add_argument("--assets", type=Path, required=True)
    prepare.add_argument("--base", type=Path, required=True)
    prepare.add_argument("--collision-manifest", type=Path, required=True)
    run = commands.add_parser("eval")
    from getup.evaluation.bfm_zero_terrain import TERRAINS, add_model_arguments
    add_model_arguments(run)
    run.add_argument("--split", choices=("calibration", "holdout"), required=True)
    run.add_argument("--terrains", choices=TERRAINS, nargs="+", default=list(TERRAINS))
    run.add_argument("--methods", nargs="+")
    run.add_argument("--batch-size", type=int, default=32)
    choose = commands.add_parser("select")
    choose.add_argument("--base", type=Path, required=True)
    choose.add_argument("--episodes", type=Path, required=True, nargs="+")
    for command in (prepare, run, choose):
        command.add_argument("--reward-config", type=Path, default=CONFIG)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.reward_config.read_text())
    {"build": candidates, "eval": evaluate, "select": select}[args.command](args, cfg)


if __name__ == "__main__":
    main()
