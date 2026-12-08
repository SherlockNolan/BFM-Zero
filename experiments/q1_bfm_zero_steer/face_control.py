"""Infer Q1 velocity-and-turn latents from paired replay states."""

import numpy as np

from .reward import LocomotionState, SteeringLatents, project_z, standing_score, unit_direction, velocity_in_heading
from .scheduler import angle_delta, project


YAW_RATES = np.array([-2.0, -1.2, -0.6, 0, 0.6, 1.2, 2.0])
HEADING_KP = 2.0
YAW_BANDWIDTH = 0.55
YAW_CORRECTION_WEIGHT = 0.85


def pelvis_heading_and_rate(qpos, qvel):
    """Heading of pelvis +X and its derivative in the world XY plane."""
    w, x, y, z = qpos[:, 3:7].T
    front_x = 1 - 2 * (y ** 2 + z ** 2)
    front_y = 2 * (x * y + w * z)
    left_z = 2 * (y * z + w * x)
    up_z = 1 - 2 * (x ** 2 + y ** 2)
    rate = (left_z * qvel[:, 4] + up_z * qvel[:, 5]) / np.maximum(front_x ** 2 + front_y ** 2, 1e-6)
    return np.arctan2(front_y, front_x), rate


def infer_turn_tables(replay, speeds, angle_step, standing_height, inverse_temperature):
    with np.load(replay, allow_pickle=False) as archive:
        qpos, qvel, embedding = (archive[key] for key in ("qpos", "qvel", "embedding"))
    yaw, yaw_rate = pelvis_heading_and_rate(qpos, qvel)
    torso_up = 1 - 2 * np.square(qpos[:, 4:6]).sum(axis=1)
    state = LocomotionState(qvel[:, :2], yaw, qpos[:, 2], torso_up, qvel[:, 3:6])
    upright = standing_score(state, standing_height)
    local = velocity_in_heading(state.velocity_xy, yaw)
    angles = np.arange(0, 360, angle_step)
    direction = unit_direction(angles)
    along = direction @ local.T
    across_direction = direction[:, [1, 0]] * np.array([-1, 1])
    across = across_direction @ local.T
    yaw_match = np.exp(-0.5 * ((yaw_rate[None, :] - YAW_RATES[:, None]) / YAW_BANDWIDTH) ** 2)
    stationary = upright * np.exp(-0.5 * np.square(local / 0.16).sum(axis=1))
    result = []
    for speed in speeds:
        if speed == 0:
            velocity_match = stationary[None, :]
        else:
            longitudinal_error = (along - speed) / max(0.18, 0.30 * speed)
            lateral_error = across / max(0.14, 0.23 * speed)
            progress = np.clip(along / max(0.11, 0.45 * speed), 0, 1)
            velocity_match = upright * progress * np.exp(-0.5 * (longitudinal_error ** 2 + lateral_error ** 2))
        reward = (velocity_match[None] * yaw_match[:, None]).astype(np.float32)
        weight = reward * np.exp(inverse_temperature * (reward - reward.max(axis=2, keepdims=True)))
        latents = project_z(weight.reshape(-1, len(qpos)) @ embedding).reshape(len(YAW_RATES), -1, 256)
        result.append(np.repeat(latents, len(angles), axis=1) if speed == 0 else latents)
    return np.stack(result, axis=1)


class TurnLatents:
    def __init__(self, speeds, latents):
        self.tables = [SteeringLatents(speeds, table) for table in latents]
        self.zero_rate = self.tables[len(YAW_RATES) // 2]

    def latent(self, speed, bearing, rate):
        upper = min(np.searchsorted(YAW_RATES, rate, side="right"), len(YAW_RATES) - 1)
        lower = upper - 1
        fraction = (rate - YAW_RATES[lower]) / (YAW_RATES[upper] - YAW_RATES[lower])
        low_z = self.tables[lower].latent(speed, bearing)
        high_z = self.tables[upper].latent(speed, bearing)
        return project((1 - fraction) * low_z + fraction * high_z)


class FaceController:
    """Track face_dir as a yaw-rate request while tracking travel in world XY."""

    def __init__(self, schedule, turns, dt, mode):
        self.base = schedule.controller(dt)
        self.turns = turns
        self.mode = mode
        self.z = schedule.table.latent(0, 0)

    def latent(self, speed, target_dir, face_dir, yaw, pelvis_velocity_xy=None):
        base_z = self.base.latent(speed, target_dir, yaw)
        if self.mode == "calibrated_mix":
            return base_z
        error = np.deg2rad(angle_delta(face_dir, yaw))
        rate = float(np.clip(HEADING_KP * error, YAW_RATES[0], YAW_RATES[-1]))
        bearing = self.base.angle - yaw
        effective_speed = min(self.base.speed, self.turns.zero_rate.speeds[-1])
        target = self.turns.latent(effective_speed, bearing, rate)
        if self.mode == "turn_delta":
            neutral = self.turns.zero_rate.latent(effective_speed, bearing)
            target = project(base_z + YAW_CORRECTION_WEIGHT * (target - neutral))
        self.z = project(self.z + self.base.weight * (target - self.z))
        return self.z
