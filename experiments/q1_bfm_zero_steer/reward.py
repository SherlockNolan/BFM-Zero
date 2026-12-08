"""Q1 adaptation of the BFM-Zero tutorial's zero-shot locomotion reward."""

from dataclasses import dataclass

import numpy as np

from ..g1_bfm_zero_getup.evaluate import project_z


@dataclass(frozen=True)
class LocomotionState:
    velocity_xy: np.ndarray
    yaw_rad: np.ndarray
    pelvis_height: np.ndarray
    torso_up: np.ndarray
    torso_gyro: np.ndarray


def unit_direction(angle_deg):
    angle_rad = np.deg2rad(angle_deg)
    return np.stack((np.cos(angle_rad), np.sin(angle_rad)), axis=-1)


def velocity_in_heading(velocity_xy, yaw_rad):
    x, y = np.moveaxis(velocity_xy, -1, 0)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.stack((c * x + s * y, -s * x + c * y), axis=-1)


def standing_score(state, standing_height):
    height_deficit = np.maximum(standing_height - state.pelvis_height, 0.0) / standing_height
    upright_distance_squared = 2 * (1 - state.torso_up)  # Q1 neutral torso up vector is world Z.
    return np.maximum(1 - 0.99 * height_deficit, 0) * np.clip(
        1 - (upright_distance_squared - 0.1) / 3, 0, 1
    )


def locomotion_reward(state, speed, angle_deg, standing_height, variant="tutorial"):
    """Reward a successor at the commanded speed and pelvis-relative bearing.

    The locomotion and stand-still formulas follow MJWLocomotionReward in
    BFM-Zero-inference-tutorial, with Q1 posture targets. The vector variant
    implements the velocity term from SMP Steering on the same CoM signal.
    """
    standing = standing_score(state, standing_height)
    if speed <= 0.01:
        dont_move = np.exp(np.log(0.1) * (state.velocity_xy / 0.2) ** 2).mean(axis=-1)
        dont_rotate = np.exp(np.log(0.1) * (state.torso_gyro / 0.1) ** 2).mean(axis=-1)
        return standing * dont_move * dont_rotate

    local = velocity_in_heading(state.velocity_xy, state.yaw_rad)
    direction = unit_direction(angle_deg)
    progress = np.sum(local * direction, axis=-1)
    if variant == "vector":
        error2 = np.sum((local - speed * direction) ** 2, axis=-1)
        return standing * np.exp(-0.5 * error2) * (progress >= 0)

    actual_speed = np.linalg.norm(local, axis=-1)
    miss = np.maximum(np.abs(actual_speed - speed) - 0.1 * speed, 0)
    move = np.exp(np.log(0.5) * (miss / (speed / 2)) ** 2)
    move = (5 * move + 1) / 6
    cosine = np.clip(progress / (actual_speed + 1e-6), -1, 1)
    angle = np.where(np.isclose(actual_speed, 0), 1, (cosine + 1) / 2)
    return standing * move * angle


class SteeringLatents:
    """A periodic speed × pelvis-relative heading grid of frozen BFM prompts."""

    def __init__(self, speeds, latents):
        self.speeds = np.asarray(speeds, dtype=float)
        self.latents = np.asarray(latents, dtype=np.float32)
        if (
            self.speeds.ndim != 1 or len(self.speeds) < 2 or self.speeds[0] != 0
            or not np.all(np.isfinite(self.speeds)) or np.any(np.diff(self.speeds) <= 0)
            or self.latents.ndim != 3 or self.latents.shape[0] != len(self.speeds)
            or self.latents.shape[1] < 2 or self.latents.shape[2] != 256
            or not np.isfinite(self.latents).all()
        ):
            raise ValueError("Expected increasing speeds from zero and a finite 256-D latent grid")
        self.angle_step_deg = 360.0 / self.latents.shape[1]

    @classmethod
    def infer(cls, state, embedding, speeds, angle_step, standing_height, temperature, variant):
        count = round(360 / angle_step)
        if not np.isclose(count * angle_step, 360):
            raise ValueError("The prompt angle step must divide 360 degrees")
        headings = np.arange(count) * angle_step
        latents = []
        for speed in speeds:
            angles = headings if speed > 0.01 else [0.0]
            scores = np.stack([
                locomotion_reward(state, speed, angle, standing_height, variant) for angle in angles
            ]).astype(np.float32)
            scaled = temperature * (scores - scores.max(axis=1, keepdims=True))
            weights = scores * np.exp(scaled)
            # Tutorial reward_wr_inference uses r * softmax(10 r). The softmax
            # denominator cancels when projecting the result to norm sqrt(256).
            inferred = project_z(weights @ embedding)
            latents.append(inferred if speed > 0.01 else np.repeat(inferred, count, axis=0))
        return cls(speeds, np.stack(latents))

    def latent(self, speed, angle_deg):
        if not np.isfinite(speed) or not 0 <= speed <= self.speeds[-1]:
            raise ValueError(f"Speed must be within [0, {self.speeds[-1]:g}] m/s")
        if not np.isfinite(angle_deg):
            raise ValueError("Direction must be finite")
        if speed == 0:
            return self.latents[0, 0]
        hi = min(np.searchsorted(self.speeds, speed, side="right"), len(self.speeds) - 1)
        lo = hi - 1
        speed_fraction = (speed - self.speeds[lo]) / (self.speeds[hi] - self.speeds[lo])
        angle_index = (angle_deg % 360) / self.angle_step_deg
        a = int(angle_index) % self.latents.shape[1]
        b = (a + 1) % self.latents.shape[1]
        angle_fraction = angle_index % 1
        at_angle = (1 - angle_fraction) * self.latents[lo:hi + 1, a] + angle_fraction * self.latents[lo:hi + 1, b]
        return project_z((1 - speed_fraction) * at_angle[0] + speed_fraction * at_angle[1])
