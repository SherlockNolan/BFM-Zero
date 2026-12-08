"""Steer latent lookup and per-episode command smoothing."""

from dataclasses import dataclass

import numpy as np

from experiments.q1_bfm_zero_steer.reward import SteeringLatents


def angle_delta(target, current):
    return (target - current + 180) % 360 - 180


def project(z):
    norm = np.linalg.norm(z)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Steer latent must be finite and nonzero")
    return (16 / norm * z).astype(np.float32)


@dataclass(frozen=True)
class Schedule:
    name: str
    table: SteeringLatents
    acceleration: float | None = None
    bearing_rate: float = 480.0
    latent_tau: float = 0.0
    feedback_gain: float = 0.0

    def controller(self, dt):
        return Controller(self, dt)


class Controller:
    def __init__(self, schedule, dt):
        self.schedule = schedule
        self.dt = dt
        self.speed = 0.0
        self.angle = None
        self.z = None
        self.correction = 0.0
        self.weight = -np.expm1(-dt / schedule.latent_tau) if schedule.latent_tau else 1.0

    def latent(self, speed, world_angle, yaw_deg, forward_progress=0.0):
        s = self.schedule
        if s.acceleration is None:
            return s.table.latent(min(speed, s.table.speeds[-1]), world_angle - yaw_deg)
        if self.angle is None:
            self.angle = world_angle
        if speed <= 0.01:
            self.speed, self.correction = 0.0, 0.0
            self.angle = world_angle
            self.z = s.table.latent(0, 0)
            return self.z
        limit = s.acceleration * self.dt
        self.speed += float(np.clip(speed - self.speed, -limit, limit))
        bound = s.bearing_rate * self.dt
        self.angle += float(np.clip(angle_delta(world_angle, self.angle), -bound, bound))
        if s.feedback_gain and self.speed >= 0.25 and abs(angle_delta(world_angle, self.angle)) < 15:
            self.correction = float(np.clip(
                self.correction + s.feedback_gain * self.dt * (speed - forward_progress), -0.28, 0.28
            ))
        effective = float(np.clip(self.speed + self.correction, 0, s.table.speeds[-1]))
        target_z = s.table.latent(effective, self.angle - yaw_deg)
        if self.z is None:
            self.z = s.table.latent(0, 0)
        self.z = project(self.z + self.weight * (target_z - self.z))
        return self.z
