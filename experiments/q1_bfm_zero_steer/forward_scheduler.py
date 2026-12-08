"""Ablate command limiting and feedback for the aligned steering task."""

from dataclasses import replace

import numpy as np

from .face_control import HEADING_KP, YAW_CORRECTION_WEIGHT, YAW_RATES, FaceController
from .reward import unit_direction
from .scheduler import angle_delta, project


SCHEDULER_MODES = ("turn_delta", "single_ema", "joint_rate", "vector_limit", "vector_feedback", "yaw_damped")
_LEGACY_MODES = ("calibrated_mix", "joint_yaw_rate", "turn_delta")
_AXIS_RAMP_MODES = ("single_ema", "joint_rate", "yaw_damped")


def _limit_vector(vector, maximum_norm):
    magnitude = np.linalg.norm(vector)
    if magnitude > maximum_norm:
        return vector * (maximum_norm / magnitude)
    return vector


class ForwardController:
    """Map world-frame travel and facing commands to one frozen actor latent."""

    def __init__(
        self,
        schedule,
        turn_latents,
        dt,
        mode="turn_delta",
        *,
        heading_kp=HEADING_KP,
        yaw_correction_weight=YAW_CORRECTION_WEIGHT,
        yaw_damping_gain=0.35,
        yaw_rate_tau=0.08,
        velocity_kp=(0.3, 0.3),
        velocity_tau=0.15,
        velocity_cap=0.30,
        stationary_table=None,
    ):
        if mode not in (*SCHEDULER_MODES, *_LEGACY_MODES):
            raise ValueError(f"Unknown forward steering controller: {mode}")
        velocity_kp = np.asarray(velocity_kp, dtype=float)
        if velocity_kp.shape != (2,) or not np.all(np.isfinite(velocity_kp) & (velocity_kp >= 0)):
            raise ValueError("Velocity feedback gains must be a nonnegative longitudinal/lateral pair")
        parameters = np.array([
            dt, heading_kp, yaw_correction_weight, velocity_tau, velocity_cap, yaw_damping_gain, yaw_rate_tau,
        ])
        if not np.all(np.isfinite(parameters) & (parameters >= 0)) or dt == 0:
            raise ValueError("Control period must be positive and controller gains and limits nonnegative")
        if mode == "calibrated_mix":
            self.legacy = FaceController(schedule, turn_latents, dt, mode)
        elif mode in _LEGACY_MODES:
            if schedule.acceleration is None:
                raise ValueError("The legacy facing controller requires a speed ramp")
            self.legacy = FaceController(schedule, turn_latents, dt, mode)
        else:
            self.legacy = None
        self.schedule = schedule
        self.turn_latents = turn_latents
        self.stationary_table = stationary_table
        self.dt = dt
        self.mode = mode
        self.heading_kp = heading_kp
        self.yaw_correction_weight = yaw_correction_weight
        self.z = schedule.table.latent(0, 0)
        self.latent_alpha = float(-np.expm1(-dt / schedule.latent_tau)) if schedule.latent_tau else 1.0
        self.axis_ramp = (
            replace(schedule, latent_tau=0, feedback_gain=0).controller(dt) if mode in _AXIS_RAMP_MODES else None
        )
        self.command_velocity = np.zeros(2)
        self.filtered_velocity = None
        self.velocity_alpha = float(-np.expm1(-dt / velocity_tau)) if velocity_tau else 1.0
        self.velocity_kp = velocity_kp
        self.velocity_cap = velocity_cap
        self.yaw_damping_gain = yaw_damping_gain
        self.yaw_alpha = float(-np.expm1(-dt / yaw_rate_tau)) if yaw_rate_tau else 1.0
        self.filtered_yaw_rate = None
        self.lookup_speed = 0.0
        self.lookup_bearing = 0.0
        self.lookup_yaw_rate = 0.0

    def latent(self, speed, target_dir, face_dir, yaw, pelvis_velocity_xy=None, *, yaw_rate=None):
        """Angles are degrees, measured XY velocity is m/s and yaw rate is rad/s."""
        if self.legacy is not None:
            z = self.legacy.latent(speed, target_dir, face_dir, yaw)
            base = self.legacy.base
            bearing = target_dir if base.angle is None else base.angle
            self.lookup_bearing = angle_delta(bearing, yaw)
            base_speed = speed if self.schedule.acceleration is None else base.speed + base.correction
            self.lookup_speed = float(np.clip(base_speed, 0, self.schedule.table.speeds[-1]))
            if self.mode != "calibrated_mix":
                self.lookup_yaw_rate = self._yaw_rate(face_dir, yaw, HEADING_KP)
            return z

        if self.axis_ramp is not None:
            base_z = self.axis_ramp.latent(speed, target_dir, yaw)
            bearing = target_dir if self.axis_ramp.angle is None else self.axis_ramp.angle
            self.lookup_bearing = angle_delta(bearing, yaw)
            base_speed = speed if self.schedule.acceleration is None else self.axis_ramp.speed
            speed_limit = self.turn_latents.zero_rate.speeds[-1] if self.mode == "joint_rate" else self.schedule.table.speeds[-1]
            self.lookup_speed = float(np.clip(base_speed, 0, speed_limit))
        else:
            base_z = self._vector_latent(speed, target_dir, yaw, pelvis_velocity_xy)

        stationary = self.stationary_table is not None and self.lookup_speed == 0
        damping = 0.0
        if self.mode == "yaw_damped":
            if yaw_rate is None or not np.isfinite(yaw_rate):
                raise ValueError("Yaw damping requires a finite measured pelvis yaw rate")
            if self.filtered_yaw_rate is None:
                self.filtered_yaw_rate = float(yaw_rate)
            else:
                self.filtered_yaw_rate += self.yaw_alpha * (yaw_rate - self.filtered_yaw_rate)
            if not stationary:
                damping = self.yaw_damping_gain * self.filtered_yaw_rate
        self.lookup_yaw_rate = self._yaw_rate(face_dir, yaw, self.heading_kp, damping)
        turns = self.stationary_table if stationary else self.turn_latents
        turn_speed = min(self.lookup_speed, turns.zero_rate.speeds[-1])
        turn_z = turns.latent(turn_speed, self.lookup_bearing, self.lookup_yaw_rate)
        mixed = turn_z
        if self.mode != "joint_rate":
            neutral = turns.zero_rate.latent(turn_speed, self.lookup_bearing)
            if stationary:
                base_z = self.schedule.table.latent(0, 0)
            mixed = project(base_z + self.yaw_correction_weight * (turn_z - neutral))
        self.z = project(self.z + self.latent_alpha * (mixed - self.z))
        return self.z

    def _yaw_rate(self, face_dir, yaw, gain, damping=0.0):
        error = np.deg2rad(angle_delta(face_dir, yaw))
        return float(np.clip(gain * error - damping, YAW_RATES[0], YAW_RATES[-1]))

    def _vector_latent(self, speed, target_dir, yaw, pelvis_velocity_xy):
        max_speed = self.schedule.table.speeds[-1]
        request = min(speed, max_speed) * unit_direction(target_dir)
        delta = request - self.command_velocity
        if self.schedule.acceleration is not None:
            delta = _limit_vector(delta, self.schedule.acceleration * self.dt)
        self.command_velocity += delta
        corrected = self.command_velocity
        if self.mode == "vector_feedback":
            corrected = self._with_velocity_feedback(speed, corrected, pelvis_velocity_xy)

        corrected = _limit_vector(corrected, max_speed)
        self.lookup_speed = min(float(np.linalg.norm(corrected)), max_speed)
        if self.lookup_speed <= 0.01:
            self.lookup_speed = 0.0
            self.lookup_bearing = angle_delta(target_dir, yaw)
        else:
            angle = np.rad2deg(np.arctan2(corrected[1], corrected[0]))
            self.lookup_bearing = angle_delta(angle, yaw)
        return self.schedule.table.latent(self.lookup_speed, self.lookup_bearing)

    def _with_velocity_feedback(self, speed, command, pelvis_velocity_xy):
        velocity = np.asarray(pelvis_velocity_xy, dtype=float)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError("Vector feedback requires finite measured pelvis XY velocity")
        if self.filtered_velocity is None:
            self.filtered_velocity = velocity.copy()
        else:
            self.filtered_velocity += self.velocity_alpha * (velocity - self.filtered_velocity)
        magnitude = np.linalg.norm(command)
        if speed <= 0.01 or magnitude <= 0.01:
            return command
        direction = command / magnitude
        error = command - self.filtered_velocity
        parallel = np.dot(error, direction) * direction
        correction = self.velocity_kp[0] * parallel + self.velocity_kp[1] * (error - parallel)
        correction = _limit_vector(correction, self.velocity_cap)
        # A feedback correction can shorten the reference but cannot reverse it.
        return command + correction - min(0.0, magnitude + np.dot(correction, direction)) * direction
