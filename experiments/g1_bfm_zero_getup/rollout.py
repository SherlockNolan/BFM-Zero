"""Shared physical get-up termination and scoring."""

import numpy as np

from .reward import is_standing, potential, step_reward
from .simulation import G1Simulation


class GetUpEpisode:
    def __init__(self, model, control, cfg, qpos, *, qvel=None, ground_height=None):
        self.cfg = cfg
        self.sim = G1Simulation(model, control, cfg, ground_height=ground_height)
        self.pose = self.sim.reset(qpos, qvel)
        self.dt = cfg["control_dt"]
        self.limit = round(cfg["horizon_seconds"] / self.dt)
        self.required_hold = round(cfg["hold_seconds"] / self.dt)
        self.initial_height = self.peak_height = self.pose.pelvis_height
        self.phi = potential(self.pose.pelvis_height, self.pose.head_height, self.pose.torso_up, cfg["inference"])
        self.steps = self.hold = self.longest_hold = 0
        self.success = self.headstand = self.invalid = False
        self.reward = self.total_reward = 0.0

    @property
    def done(self):
        return self.success or self.invalid or self.steps >= self.limit

    def advance(self, action):
        self.steps += 1
        sim = self.sim
        if np.isfinite(action).all():
            self.pose = sim.step(action)
            self.invalid = not (
                np.isfinite(sim.data.qpos).all() and np.isfinite(sim.data.qvel).all()
                and abs(sim.data.time - self.steps * self.dt) <= 1e-6
            )
        else:
            self.invalid = True
        pose = self.pose
        standing = not self.invalid and is_standing(pose, self.cfg["standing"])
        self.hold = self.hold + 1 if standing else 0
        self.longest_hold = max(self.longest_hold, self.hold)
        self.peak_height = max(self.peak_height, pose.pelvis_height)
        new_headstand = (
            not self.headstand and pose.torso_up < -0.5
            and pose.pelvis_height - pose.head_height > self.cfg["reward"].get("headstand_height_gap_m", 0.20)
            and pose.head_load > self.cfg["reward"]["headstand_min_load_bw"]
        )
        self.headstand |= new_headstand
        self.success = self.hold >= self.required_hold
        self.reward, self.phi = step_reward(
            pose, self.phi, standing, sim.torque, sim.torque_limits, self.cfg,
            success=self.success and not self.headstand,
            timeout=self.steps == self.limit and not self.success,
            invalid=self.invalid, new_headstand=new_headstand,
        )
        self.total_reward += self.reward

    def result(self, method, family, case):
        return {
            "method": method, "reset": family, "case": case,
            "success": self.success, "no_headstand_success": self.success and not self.headstand,
            "headstand": self.headstand, "invalid": self.invalid,
            "hold_seconds": round(self.longest_hold * self.dt, 3),
            "success_time_s": round(self.steps * self.dt, 3) if self.success else None,
            "pelvis_initial_m": self.initial_height, "pelvis_peak_m": self.peak_height,
            "pelvis_final_m": self.pose.pelvis_height, "episode_return": self.total_reward,
        }

    def scalars(self):
        pose = self.pose
        return [pose.pelvis_height, pose.head_height, pose.torso_up, *pose.foot_load, self.hold, self.reward]
