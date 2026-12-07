"""Infer Q1 get-up latents from replay and select schedules on paired rollouts."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import yaml

from ..g1_bfm_zero_getup.evaluate import ROOT, project_z
from ..g1_bfm_zero_getup.reward import potential
from ..g1_bfm_zero_getup.simulation import POSE_AXES
from ..g1_bfm_zero_getup_shaping.evaluate import load_config, read_prompts, save_prompts
from ..g1_bfm_zero_getup_shaping.shaping import Prompt, prompt_from_scores
CONFIG = Path(__file__).resolve().parent / "configs/shaping.yaml"
ROBOT = ROOT / "humanoidverse/config/robot/q1/q1_22dof.yaml"


def build(assets, config, *, support_weight=None):
    with np.load(assets / "successor_states.npz") as replay:
        obs, qpos, features = (replay[k] for k in ("privileged", "qpos", "embedding"))
    cfg = config["evaluation"]["inference"]
    sweep = config["prompt_sweep"]
    height = obs[:, 0]
    position = obs[:, 1:70].reshape(-1, 23, 3)
    rotation = obs[:, 70:214].reshape(-1, 24, 6)
    velocity = obs[:, 214:286].reshape(-1, 24, 3)
    angular = obs[:, 286:358].reshape(-1, 24, 3)

    # Q1 heading-relative body order in humanoidverse/config/robot/q1/q1_22dof.yaml.
    up = rotation[:, 14, 5]
    head = height + position[:, 22, 2]
    feet = position[:, [5, 11]]
    foot_height = height + feet[..., 2].max(axis=1)
    foot_speed = np.linalg.norm(velocity[:, [6, 12], :2], axis=-1).max(axis=1)
    spin = np.linalg.norm(angular[:, 0], axis=1)
    speed = np.linalg.norm(velocity[:, 0], axis=1)
    foot_floor = np.clip((0.105 - foot_height) / 0.075, 0, 1)
    quiet = np.exp(-0.5 * ((speed / 0.38) ** 2 + (spin / 1.35) ** 2 + (foot_speed / 0.32) ** 2))
    tall = np.clip((height - 0.24) / 0.18, 0, 1)
    straight = np.clip((up - 0.65) / 0.30, 0, 1)
    baseline = tall * (0.35 * potential(height, head, up, cfg) + 0.65 * straight * foot_floor * quiet)
    temperature = cfg["softmax_temperature"]
    prompts = {
        "getup_reward": Prompt(prompt_from_scores(features, baseline, temperature)),
        "getup_reward_linear": Prompt(project_z(baseline @ features)),
        "standing_goal": Prompt(features[np.argmax(baseline)]),
    }

    delta = feet[:, 0, :2] - feet[:, 1, :2]
    planar = np.linalg.norm(delta, axis=1)
    lateral = np.abs(delta[:, 1])
    center = np.linalg.norm(feet[..., :2].mean(axis=1), axis=1)
    spread = (
        (np.maximum(planar - 0.32, 0) / 0.17) ** 2
        + (np.maximum(lateral - 0.24, 0) / 0.13) ** 2
        + (np.maximum(center - 0.07, 0) / 0.17) ** 2
    )
    for strength in sweep["stance_strengths"]:
        narrow_score = baseline * np.exp(-strength * spread)
        prompts[f"stance_{strength:g}"] = Prompt(prompt_from_scores(features, narrow_score, temperature))
    stand = prompts[f"stance_{sweep['stance_strengths'][0]:g}"].stand
    prompts["shaped_getup"] = Prompt(stand)

    joints = yaml.safe_load(ROBOT.read_text())["robot"]["dof_names"]
    hips = [7 + joints.index(f"{side}_hip_roll_joint") for side in ("left", "right")]
    knees = [7 + joints.index(f"{side}_knee_joint") for side in ("left", "right")]
    hip = np.abs(qpos[:, hips]).max(axis=1)
    knee = qpos[:, knees].max(axis=1)
    bend = 0.15 + 0.85 * np.clip((knee - 0.48) / 1.1, 0, 1)
    compact = np.exp(-spread - 0.5 * (np.maximum(hip - 0.65, 0) / 0.25) ** 2) * bend
    if support_weight is not None:
        if support_weight.shape != compact.shape:
            raise ValueError("Expected one support weight per replay successor")
        compact *= support_weight
    # Distal forearm points from the elbow-link frames. Contact forces are
    # measured by MuJoCo when selecting a schedule, not inferred from replay.
    hand = position[:, [17, 21]] + 0.204 * rotation[:, [18, 22], :3] - 0.01 * rotation[:, [18, 22], 3:]
    hand_height = height + hand[..., 2].min(axis=1)
    supports = {
        "hand": np.exp(-0.5 * ((hand_height - 0.035) / 0.085) ** 2) * np.clip((up + 0.12) / 0.65, 0, 1),
        "crouch": foot_floor * np.clip((up - 0.25) / 0.65, 0, 1),
    }
    anchors = {}
    low_h, middle_h, high_h = sweep["hand_heights_m"]
    switch_delta = sweep["two_phase_switch_m"]
    for target_height in (low_h, middle_h, high_h):
        for mode, support in supports.items():
            score = compact * support * np.exp(-0.5 * ((height - target_height) / 0.070) ** 2)
            mean = prompt_from_scores(features, score, temperature)
            anchors[mode, target_height] = mean
            switch_h = target_height + switch_delta
            for seconds in sweep["phase_seconds"]:
                prompts[f"{mode}_{target_height:g}m_{seconds:g}s"] = Prompt(stand, mean, seconds, switch_h)
            if mode == "hand":
                prompts[f"{mode}_{target_height:g}m_goal"] = Prompt(
                    stand, features[np.argmax(score)], 0.9, switch_h,
                )

    low = Prompt(stand, anchors["hand", low_h], 0.9, low_h + switch_delta)
    for h in (middle_h, high_h):
        prompts[f"hand_low_to_{h:g}m"] = replace(
            low, middle=anchors["hand", h], middle_seconds=0.9, middle_height=h + switch_delta,
        )
    direct = Prompt(stand, anchors["hand", middle_h], 0.9, middle_h + switch_delta)
    transfer = prompts[f"hand_low_to_{middle_h:g}m"]
    middle_score = compact * np.exp(-0.5 * ((height - middle_h) / 0.070) ** 2) * np.clip((up + 0.12) / 0.65, 0, 1)
    one_hand = {
        side: prompt_from_scores(
            features, middle_score * np.exp(-0.5 * ((height + hand[:, i, 2] - 0.035) / 0.085) ** 2), temperature,
        )
        for i, side in enumerate(("left", "right"))
    }
    for seconds in sweep["refinement_seconds"]:
        prompts[f"hand_{middle_h:g}m_{seconds:g}s"] = replace(direct, switch_seconds=seconds)
        for side, early in one_hand.items():
            prompts[f"hand_{side}_{seconds:g}s"] = replace(direct, early=early, switch_seconds=seconds)
    for seconds in sweep["refinement_middle_seconds"]:
        prompts[f"hand_transfer_{seconds:g}s"] = replace(transfer, middle_seconds=seconds)
    prompts["hand_transfer_blend"] = replace(transfer, middle=project_z(0.7 * transfer.middle + 0.3 * stand))
    return prompts


def select(source, paths):
    rows = []
    for path in paths:
        with path.open(newline="") as file:
            rows.extend(csv.DictReader(file))
    groups = {}
    for row in rows:
        if row["orientation"] in POSE_AXES and row["method"] in source:
            groups.setdefault((row["orientation"], row["method"]), []).append(row)

    def rank(cases):
        return (
            sum(r["no_headstand_success"] == "True" for r in cases),
            sum(r["hand_narrow_success"] == "True" for r in cases),
            sum(r["narrow_success"] == "True" for r in cases),
            np.mean([float(r["shaped_return"]) for r in cases]),
        )
    chosen = {}
    for pose in POSE_AXES:
        methods = {method: cases for (family, method), cases in groups.items() if family == pose}
        if not methods:
            raise ValueError(f"No sweep cases with observed orientation {pose}")
        chosen[pose] = max(methods, key=lambda method: rank(methods[method]))
    prompts = {
        "getup_reward": source["getup_reward"],
        "getup_reward_linear": source["getup_reward_linear"],
        "shaped_getup": source["shaped_getup"],
        **{f"shaped_getup:{pose}": source[method] for pose, method in chosen.items()},
    }
    return prompts, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_args = commands.add_parser("build")
    build_args.add_argument("--assets", type=Path, required=True)
    build_args.add_argument("--config", type=Path, default=CONFIG)
    select_args = commands.add_parser("select")
    select_args.add_argument("--source", type=Path, required=True)
    select_args.add_argument("--sweep", type=Path, nargs="+", required=True)
    for command in (build_args, select_args):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "build":
        prompts = build(args.assets, load_config(args.config))
    else:
        prompts, chosen = select(read_prompts(args.source), args.sweep)
        args.output.with_suffix(".json").write_text(json.dumps(chosen, indent=2) + "\n")
        print(json.dumps(chosen))
    save_prompts(args.output, prompts)
    print(" ".join(prompts))


if __name__ == "__main__":
    main()
