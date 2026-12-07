"""Scalar monitoring for the original online FB-CPR-Aux training loop."""

from __future__ import annotations

import json
import math
import os
import re
import time
import warnings
from pathlib import Path

import torch


_LEARNER_TAGS = {
    "fb_loss": "Loss/forward_backward_loss",
    "orth_loss": "Loss/orthogonality_loss",
    "disc_loss": "Loss/discriminator_loss",
    "disc_expert_loss": "Loss/discriminator_expert_loss",
    "disc_train_loss": "Loss/discriminator_replay_loss",
    "disc_wgan_gp_loss": "Loss/discriminator_gradient_penalty",
    "actor_loss": "Loss/policy_loss",
    "critic_loss": "Loss/discriminator_critic_loss",
    "aux_critic_loss": "Loss/aux_critic_loss",
    "mean_disc_reward": "Reward/replay/discriminator_step_mean",
    "mean_aux_reward": "Reward/replay/normalized_aux_step_mean",
    "Q_fb": "Rollout/fb_value_mean",
    "Q_discriminator": "Rollout/discriminator_value_mean",
    "Q_aux": "Rollout/aux_value_mean",
}
_TRACKING_METRICS = frozenset({
    "emd",
    "proximity",
    "distance",
    "obs_state_emd",
    "obs_state_proximity",
    "obs_state_distance",
    "joint_angle_l2_rad",
    "joint_velocity_l2_rad_s",
    "joint_acceleration_l2_rad_s2",
})


class TrainingMonitor:
    """Accumulate real rollout statistics on the device and write windowed scalars."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.metrics_dir = self.run_dir / "metrics"
        self.events_dir = self.run_dir / "tensorboard"
        self.enabled = int(os.environ.get("RANK", "0")) == 0
        self.learner_updates = 0
        self.collection_time = 0.0
        self.learning_time = 0.0
        self._window_started = time.perf_counter()
        self._step_count = 0
        self._last_written = -1
        self._warning_tags: set[str] = set()
        self._component_names: tuple[str, ...] = ()
        self._episode_returns: torch.Tensor | None = None

    def __enter__(self):
        if self.enabled:
            from torch.utils.tensorboard import SummaryWriter

            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            self._events = SummaryWriter(log_dir=str(self.events_dir), flush_secs=15)
            self._scalars = (self.metrics_dir / "scalars.jsonl").open("a", encoding="utf-8", buffering=1)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.enabled:
            try:
                self._events.close()
            finally:
                self._scalars.close()

    def start_window(self) -> None:
        self._window_started = time.perf_counter()

    def discard_partial_episodes(self) -> None:
        """Evaluation can reset the shared environment partway through episodes."""
        if self._episode_returns is not None:
            self._episode_returns.zero_()

    @torch.no_grad()
    def observe(self, step: dict) -> None:
        reward = step["reward"]
        components = step["reward_components"]
        totals = torch.stack((reward, *components.values()))
        if self._episode_returns is None:
            self._component_names = tuple(components)
            self._episode_returns = torch.zeros_like(totals)
            self._step_sums = torch.zeros_like(totals[:, 0])
            self._episode_sums = torch.zeros_like(totals[:, 0])
            self._episode_and_action = totals.new_zeros(5)
        if tuple(components) != self._component_names:
            raise ValueError("Environment reward components changed within the run.")

        done = step["done"]
        self._step_sums.add_(totals.sum(dim=1))
        self._episode_returns.add_(totals)
        self._episode_sums.add_(self._episode_returns.masked_fill(~done, 0).sum(dim=1))
        self._episode_returns.masked_fill_(done, 0)
        self._episode_and_action.add_(
            torch.stack(
                (
                    done.sum(),
                    step["episode_lengths"].masked_fill(~done, 0).sum(),
                    (done & step["timeouts"]).sum(),
                    step["action_norm_sum"],
                    step["action_saturation_rate"] * reward.numel(),
                )
            )
        )
        self._step_count += reward.numel()

    def log_training(
        self,
        env_steps: int,
        learner_metrics: dict,
        aux_reward_scales: dict,
        replay_size: int,
    ) -> None:
        if not self._step_count:
            return
        elapsed = time.perf_counter() - self._window_started
        steps = self._step_count
        part_count = len(self._component_names) + 1
        sums = torch.cat((self._step_sums, self._episode_sums, self._episode_and_action)).cpu().tolist()
        episodes, lengths, timeouts, action_norm, action_saturation = sums[2 * part_count :]
        scalars = {
            "Reward/total_step_mean": sums[0] / steps,
            "Policy/action_norm_mean": action_norm / steps,
            "Policy/action_saturation_rate": action_saturation / steps,
            "Rollout/replay_size": replay_size,
            "Perf/learner_updates": self.learner_updates,
            "Perf/collection_time": self.collection_time,
            "Perf/learning_time": self.learning_time,
            "Perf/log_window_time": elapsed,
        }
        if elapsed > 0:
            scalars["Perf/total_fps"] = steps / elapsed
        if self.collection_time > 0:
            scalars["Perf/env_steps_per_second"] = steps / self.collection_time
        for index, name in enumerate(self._component_names, start=1):
            scalars[f"Reward/step/{name}_mean"] = sums[index] / steps
        if episodes:
            scalars["Train/mean_reward"] = sums[part_count] / episodes
            scalars["Train/mean_episode_length"] = lengths / episodes
            scalars["Episode/termination/timeout_rate"] = timeouts / episodes
            scalars["Episode/termination/terminated_rate"] = (episodes - timeouts) / episodes
            for index, name in enumerate(self._component_names, start=1):
                scalars[f"Reward/episode/{name}_sum"] = sums[part_count + index] / episodes
        for name, tag in _LEARNER_TAGS.items():
            if name in learner_metrics:
                scalars[tag] = learner_metrics[name]
        for name, scale in aux_reward_scales.items():
            key = f"aux_rew/{name}"
            if scale and key in learner_metrics:
                scalars[f"Reward/replay/{name}_weighted_step_mean"] = learner_metrics[key] * scale
        self._write(env_steps, "train", scalars)
        self._step_sums.zero_()
        self._episode_sums.zero_()
        self._episode_and_action.zero_()
        self._step_count = 0
        self.collection_time = 0.0
        self.learning_time = 0.0
        self.start_window()

    def log_evaluation(self, env_steps: int, name: str, metrics: dict | None) -> None:
        if not metrics:
            return
        name = "tracking" if name == "humanoidverse_tracking_eval" else re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        scalars = {
            f"Metrics/Task/{name}/{key.replace('#std', '_std')}": value
            for key, value in metrics.items()
            if key.removesuffix("#std") in _TRACKING_METRICS
        }
        self._write(env_steps, "evaluation", scalars)

    def _write(self, env_steps: int, source: str, scalars: dict) -> None:
        if env_steps < self._last_written:
            raise ValueError("TensorBoard steps must use nondecreasing environment transitions.")
        self._last_written = env_steps
        valid = {}
        for tag, value in scalars.items():
            value = float(value)
            if math.isfinite(value):
                valid[tag] = value
                self._events.add_scalar(tag, value, global_step=env_steps)
            elif tag not in self._warning_tags:
                self._warning_tags.add(tag)
                warnings.warn(f"Skipping non-finite TensorBoard scalar {tag}.", RuntimeWarning, stacklevel=2)
        if valid:
            self._scalars.write(json.dumps({"env_steps": env_steps, "source": source, "scalars": valid}, allow_nan=False) + "\n")
