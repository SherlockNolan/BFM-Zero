"""Physical get-up scoring and the state-only reward for BFM-Zero inference."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Posture:
    pelvis_height: float
    head_height: float
    torso_up: float
    root_speed: float
    root_angular_speed: float
    foot_speed: tuple[float, float]
    foot_load: tuple[float, float]
    other_load: float
    head_load: float
    hand_load: tuple[float, float] = (0.0, 0.0)


def potential(pelvis_height, head_height, torso_up, goals):
    return (
        0.4 * np.clip(pelvis_height / goals["goal_pelvis_height_m"], 0, 1)
        + 0.3 * np.clip(head_height / goals["goal_head_height_m"], 0, 1)
        + 0.3 * np.clip((torso_up + 1) / 2, 0, 1)
    )


def is_standing(pose, settings):
    return (
        pose.pelvis_height >= settings["pelvis_height_m"]
        and pose.head_height >= settings["head_height_m"]
        and pose.torso_up >= settings["torso_up"]
        and pose.root_speed <= settings["max_root_speed_m_s"]
        and pose.root_angular_speed <= settings["max_root_angular_speed_rad_s"]
        and max(pose.foot_speed) <= settings["max_foot_speed_m_s"]
        and min(pose.foot_load) >= settings["min_each_foot_load_bw"]
        and pose.other_load <= settings["max_other_load_bw"]
    )


def inference_reward(obs, cfg):
    """Score the official 31-body, heading-relative successor observations.

    The saved state samples have kinematics but no measured contact forces or
    elapsed standing time. Foot height and speed provide the support cue here.
    """
    if obs.ndim != 2 or obs.shape[1] != 463:
        raise ValueError("The official G1 privileged observation must have 463 features")
    position = obs[:, 1:91].reshape(-1, 30, 3)
    rotation = obs[:, 91:277].reshape(-1, 31, 6)
    velocity = obs[:, 277:370].reshape(-1, 31, 3)
    angular = obs[:, 370:463].reshape(-1, 31, 3)
    height = obs[:, 0]
    # Published 29 DoF body order plus the virtual head at index 30.
    head = height + position[:, 29, 2]
    up = rotation[:, 15, 5]
    foot_height = height[:, None] + position[:, [5, 11], 2]
    foot_speed = np.linalg.norm(velocity[:, [6, 12], :2], axis=-1).max(axis=1)
    base_speed = np.linalg.norm(velocity[:, 0], axis=1)
    base_angular = np.linalg.norm(angular[:, 0], axis=1)

    tall = np.clip((height - 0.5) / 0.24, 0, 1)
    straight = np.clip((up - 0.65) / 0.30, 0, 1)
    near_floor = np.clip((0.18 - foot_height.max(axis=1)) / 0.14, 0, 1)
    quiet = np.exp(-0.5 * ((base_speed / 0.4) ** 2 + (base_angular / 1.0) ** 2 + (foot_speed / 0.35) ** 2))
    return 0.35 * tall * potential(height, head, up, cfg) + 0.65 * tall * straight * near_floor * quiet


def step_reward(pose, previous_phi, standing, torque, limits, cfg, *, success, timeout, invalid, new_headstand):
    settings = cfg["reward"]
    dt = cfg["control_dt"]
    if invalid:
        return -settings["invalid_cost"], previous_phi

    phi = potential(pose.pelvis_height, pose.head_height, pose.torso_up, cfg["inference"])
    effort = np.mean((torque / limits) ** 2)
    slip = np.mean(np.asarray(pose.foot_speed) * np.clip(np.asarray(pose.foot_load) * 5.0, 0, 1))
    score = settings["potential_weight"] * (phi - previous_phi)
    score += dt * (
        settings["standing_bonus_per_s"] * standing
        - settings["time_cost_per_s"] * (not standing)
        - settings["effort_cost_per_s"] * effort
        - settings["slip_cost_per_s"] * slip
    )
    score += settings["success_bonus"] * success
    score -= settings["timeout_cost"] * timeout + settings["headstand_cost"] * new_headstand
    return float(score), float(phi)
