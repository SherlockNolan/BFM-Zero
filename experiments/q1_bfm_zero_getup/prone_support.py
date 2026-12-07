"""Evaluate palm-assisted prone get-up with the frozen Q1 BFM-Zero actor."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from ..g1_bfm_zero_getup_shaping.evaluate import load_config, read_prompts, save_prompts
from .clearance import FEET, blend, calibration_groups, evaluate, with_orientation
from .prompts import CONFIG as GETUP_CONFIG, build


CONFIG = Path(__file__).resolve().parent / "configs/prone_support.yaml"
ARMS = ("left_elbow_link", "right_elbow_link")


def replay_palm_weights(obs, manifest):
    positions = obs[:, 1:70].reshape(-1, 23, 3)
    rotations = obs[:, 70:214].reshape(-1, 24, 6)[:, [18, 22]]
    x, z = rotations[..., :3], rotations[..., 3:]
    axis_height = np.stack((x[..., 2], np.cross(z, x)[..., 2], z[..., 2]), axis=-1)
    palms = [manifest["links"]["replace"][arm][1] for arm in ARMS]
    center = np.asarray([box["center_m"] for box in palms])
    half_size = np.asarray([box["size_m"] for box in palms]) * 0.5
    height = obs[:, 0, None] + positions[:, [17, 21], 2]
    palm_bottom = height + (center * axis_height).sum(axis=-1) - (half_size * np.abs(axis_height)).sum(axis=-1)
    palm_ready = np.exp(-0.5 * np.square((palm_bottom - 0.025) / 0.055)).max(axis=1)
    velocity = obs[:, 214:286].reshape(-1, 24, 3)
    swing = np.linalg.norm(velocity[:, [6, 12]] - velocity[:, :1], axis=-1).max(axis=1)
    calm = np.exp(-0.5 * np.square(np.maximum(swing - 0.35, 0) / 0.8))
    return 0.1 + 0.9 * palm_ready, 0.1 + 0.9 * palm_ready * calm


def candidates(args):
    result = read_prompts(args.base)
    library = read_prompts(args.library)
    current = result["shaped_getup:prone"]
    if args.refine:
        champion = read_prompts(args.refine)["palm_control:prone"]
        proposals = {"prone_v1": champion}
        for seconds in (0.34, 0.39, 0.50, 0.58, 0.67):
            proposals[f"prone_time_{seconds:g}s"] = replace(champion, switch_seconds=seconds)
        soft = result["getup_reward"].stand
        proposals["prone_stand_soft"] = replace(champion, stand=soft)
        proposals["prone_stand_mix"] = replace(champion, stand=blend(champion.stand, soft, 0.35))
        proposals["prone_stand_narrow"] = replace(champion, stand=library["stance_2.2"].stand)
        proposals["prone_stand_goal"] = replace(champion, stand=library["standing_goal"].stand)
        for weight in (0.12, 0.23):
            proposals[f"prone_early_mix_{weight:g}"] = replace(champion, early=blend(champion.early, current.early, weight))
        for name, prompt in proposals.items():
            with_orientation(result, name, "prone", prompt)
        save_prompts(args.output, result)
        print(f"{len(proposals)} refined prone candidates", flush=True)
        return
    names = (
        "hand_low_to_0.23m", "hand_low_to_0.3m", "hand_0.15m_0.45s", "hand_0.23m_0.45s",
        "hand_0.23m_0.9s", "hand_0.3m_0.45s", "hand_transfer_0.64s", "hand_transfer_blend",
        "hand_left_0.58s", "hand_right_0.58s",
    )
    proposals = {f"prone_{key}": replace(library[key], stand=current.stand) for key in names}
    palm = proposals["prone_hand_low_to_0.23m"]
    proposals["prone_hand_then_crouch"] = replace(
        palm, middle=current.early, middle_height=0.29, middle_seconds=0.55,
    )
    proposals["prone_hand_crouch_mix"] = replace(
        palm, early=blend(palm.early, current.early, 0.35), switch_seconds=0.65,
    )
    with np.load(args.assets / "successor_states.npz") as replay:
        weights = replay_palm_weights(replay["privileged"], json.loads(args.collision_manifest.read_text()))
    config = load_config(GETUP_CONFIG)
    for flavor, weight in zip(("palm", "palm_calm"), weights, strict=True):
        fitted = build(args.assets, config, support_weight=weight)
        for tag, name in (("medium", "hand_low_to_0.23m"), ("tall", "hand_low_to_0.3m")):
            variant = replace(fitted[name], stand=current.stand)
            proposals[f"prone_{flavor}_{tag}"] = variant
            if tag == "medium":
                proposals[f"prone_{flavor}_short"] = replace(variant, switch_seconds=0.48)
    for name, prompt in proposals.items():
        with_orientation(result, name, "prone", prompt)
    save_prompts(args.output, result)
    print(f"{len(proposals)} prone candidates", flush=True)


class ProneSupport:
    def __init__(self, recovery, cfg):
        self.episode = recovery.episode
        sim = self.episode.sim
        self.cfg = cfg
        self.dt = sim.model.opt.timestep
        self.floor = sim.floor
        self.palms = {sim.model.geom(f"{arm}_palm_col").id for arm in ARMS}
        self.feet = {body: i for i, body in enumerate(sim.feet)}
        self.force, self.velocity = np.empty(6), np.empty(6)
        self.steps = self.support_steps = self.support_run = self.air_swing_steps = 0
        self.pre_palm_swing_steps = 0
        self.support_start_height = self.support_height = self.support_time = None
        self.rise_time = self.transfer_time = None
        self.swing_cost = self.spin_cost = self.palm_peak = self.air_speed_peak = self.rotation_peak = 0.0
        self.unloaded_spin_cost = 0.0
        self.foot_contact_steps = 0
        self.foot_contact_peak = 0.0

    def __call__(self, sim):
        model, data, cfg = sim.model, sim.data, self.cfg
        self.steps += 1
        time = self.steps * self.dt
        height = self.episode.pose.pelvis_height
        palm = foot_load_l = foot_load_r = foot_contact = 0.0
        feet = self.feet
        for i, contact in enumerate(data.contact):
            a, b = contact.geom1, contact.geom2
            if contact.efc_address < 0:
                continue
            if self.floor in (a, b):
                robot = b if a == self.floor else a
                body = model.geom_bodyid[robot]
                if robot in self.palms or body in feet:
                    mj.mj_contactForce(model, data, i, self.force)
                    vertical = abs(float(self.force[:3] @ contact.frame.reshape(3, 3)[:, 2])) / sim.body_weight
                    if robot in self.palms:
                        palm += vertical
                    elif feet[body] == 0:
                        foot_load_l += vertical
                    else:
                        foot_load_r += vertical
            else:
                l, r = model.geom_bodyid[a], model.geom_bodyid[b]
                if l != r and l in feet and r in feet:
                    mj.mj_contactForce(model, data, i, self.force)
                    foot_contact += max(float(self.force[0]), 0.0)
        self.foot_contact_steps += foot_contact >= 1.0
        self.foot_contact_peak = max(self.foot_contact_peak, foot_contact)
        low = height <= cfg["low_pelvis_height_m"]
        if low:
            self.palm_peak = max(self.palm_peak, palm)
            spin = float(np.linalg.norm(data.qvel[[3, 5]]))
            self.rotation_peak = max(self.rotation_peak, spin)
            self.spin_cost += self.dt * max((spin - cfg["roll_yaw_limit_rad_s"]) / 2, 0) ** 2
            if foot_load_l + foot_load_r < cfg["air_max_foot_load_bw"]:
                if palm < cfg["palm_min_load_bw"]:
                    angular_speed = float(np.linalg.norm(data.qvel[3:6]))
                    self.unloaded_spin_cost += self.dt * max((angular_speed - 2.5) / 2, 0) ** 2
                rotation = data.xmat[sim.pelvis].reshape(3, 3)
                angular = rotation @ data.qvel[3:6]
                speed = 0.0
                for foot in feet:
                    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_XBODY, foot, self.velocity, 0)
                    rigid = data.qvel[:3] + np.cross(angular, data.xpos[foot] - data.xpos[sim.pelvis])
                    speed = max(speed, float(np.linalg.norm(self.velocity[3:] - rigid)))
                self.air_speed_peak = max(self.air_speed_peak, speed)
                swinging = speed > cfg["air_swing_limit_m_s"]
                self.air_swing_steps += swinging
                self.pre_palm_swing_steps += swinging and self.support_time is None
                self.swing_cost += self.dt * max(speed - cfg["air_swing_limit_m_s"], 0) ** 2
        if low and palm >= cfg["palm_min_load_bw"]:
            if self.support_run == 0:
                self.support_start_height = height
            self.support_run += 1
            self.support_steps += 1
            if self.support_run * self.dt + 1e-8 >= cfg["palm_hold_s"]:
                self.support_height = self.support_start_height
                self.support_time = time
        else:
            self.support_run = 0
        if (self.rise_time is None and self.support_time is not None
                and time - self.support_time <= cfg["palm_rise_window_s"]
                and height >= self.support_height + cfg["palm_rise_m"]
                and not self.episode.headstand):
            self.rise_time = time
        if (self.transfer_time is None and self.rise_time is not None and height >= 0.28
                and time > self.rise_time and palm < cfg["palm_min_load_bw"]
                and min(foot_load_l, foot_load_r) >= 0.05 and foot_load_l + foot_load_r >= 0.65
                and not self.episode.headstand):
            self.transfer_time = time

    def result(self):
        return {
            "palm_rise": self.rise_time is not None, "palm_to_feet": self.transfer_time is not None,
            "palm_rise_time_s": self.rise_time, "palm_support_s": self.support_steps * self.dt,
            "palm_peak_bw": self.palm_peak, "air_swing_s": self.air_swing_steps * self.dt,
            "pre_palm_swing_s": self.pre_palm_swing_steps * self.dt,
            "air_speed_peak_m_s": self.air_speed_peak, "low_roll_yaw_peak_rad_s": self.rotation_peak,
            "air_swing_cost": self.swing_cost, "roll_yaw_cost": self.spin_cost,
            "unloaded_spin_cost": self.unloaded_spin_cost,
            "foot_contact_s": self.foot_contact_steps * self.dt, "foot_force_peak_n": self.foot_contact_peak,
        }


def select(args, cfg):
    prompts = read_prompts(args.base)
    groups, counts, eligible, reference = calibration_groups(args.episodes, cfg)
    if args.near_best_stood is not None:
        minimum = max(counts[k][0] for k in eligible) - args.near_best_stood
        eligible = [k for k in eligible if counts[k][0] >= minimum]
    picks = {}
    for name, w in cfg["objectives"].items():
        def score(method):
            return np.mean([
                float(r["shaped_return"]) + w["palm"] * (r["palm_rise"] == "True")
                + w["transfer"] * (r["palm_to_feet"] == "True") - w["swing"] * float(r["air_swing_cost"])
                - w["rotation"] * (float(r["roll_yaw_cost"]) + 0.5 * float(r.get("unloaded_spin_cost", 0)))
                for r in groups[method]
            ])

        selected = max(eligible, key=score)
        picks[name] = {
            "source": selected, "reward": float(score(selected)), "original_reward": float(score("shaped_getup")),
            "safe_stood": counts[selected][0], "narrow_stood": counts[selected][1],
        }
        with_orientation(prompts, name, "prone", prompts[f"{selected}:prone"])
    save_prompts(args.output, prompts)
    args.output.with_suffix(".json").write_text(json.dumps({
        "selected": picks, "eligible": eligible, "calibration_cases": reference,
    }, indent=2) + "\n")
    print(json.dumps(picks, indent=2))


def main():
    from getup.evaluation.bfm_zero_terrain import TERRAINS, add_model_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("build")
    for arg in ("assets", "base", "library", "collision-manifest"):
        setup.add_argument("--" + arg, type=Path, required=True)
    setup.add_argument("--refine", type=Path)
    run = commands.add_parser("eval")
    add_model_arguments(run)
    run.add_argument("--split", choices=("calibration", "holdout"), required=True)
    run.add_argument("--terrains", choices=TERRAINS, nargs="+", default=list(TERRAINS))
    run.add_argument("--methods", nargs="+")
    run.add_argument("--holdout-levels", type=int, nargs="+")
    run.add_argument("--batch-size", type=int, default=32)
    choose = commands.add_parser("select")
    choose.add_argument("--base", type=Path, required=True)
    choose.add_argument("--episodes", type=Path, nargs="+", required=True)
    choose.add_argument("--near-best-stood", type=int)
    for command in (setup, run, choose):
        command.add_argument("--reward-config", type=Path, default=CONFIG)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.reward_config.read_text())
    if args.command == "build":
        candidates(args)
    elif args.command == "eval":
        if args.holdout_levels:
            cfg["holdout_levels"] = args.holdout_levels
        evaluate(args, cfg, pose="prone", make_meter=ProneSupport)
    else:
        select(args, cfg)


if __name__ == "__main__":
    main()
