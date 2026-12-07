"""Exercise the Q1 training scalar contract and read back the actual event file."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bfm_zero_q1.monitoring import TrainingMonitor


class TrainingMonitorTest(unittest.TestCase):
    def test_completed_episode_windows_and_scalar_axes(self):
        def step(rewards, done, timeout, lengths):
            reward = torch.tensor(rewards, dtype=torch.float32)
            return {
                "reward": reward,
                "reward_components": {"test_component": reward},
                "done": torch.tensor(done, dtype=torch.bool),
                "timeouts": torch.tensor(timeout, dtype=torch.bool),
                "episode_lengths": torch.tensor(lengths),
                "action_norm_sum": torch.tensor(6.0),
                "action_saturation_rate": torch.tensor(0.25),
            }

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"RANK": "0"}):
            path = Path(temp)
            with TrainingMonitor(path) as monitor:
                monitor.observe(step([-1, -2], [False, False], [False, False], [1, 1]))
                monitor.log_training(2, {}, {}, replay_size=2)
                monitor.observe(step([-3, -4], [True, False], [True, False], [2, 2]))
                monitor.learner_updates = 1
                with self.assertWarnsRegex(RuntimeWarning, "Skipping non-finite"):
                    monitor.log_training(
                        4,
                        {"actor_loss": 1.25, "fb_loss": float("nan"), "aux_rew/penalty_slippage": 0.5},
                        {"penalty_slippage": -2.0},
                        replay_size=4,
                    )
                monitor.log_evaluation(4, "humanoidverse_tracking_eval", {"emd": 0.2, "motion_id": 5})
                monitor.discard_partial_episodes()
                monitor.observe(step([-3, -1], [False, True], [False, False], [1, 1]))
                monitor.log_training(6, {}, {}, replay_size=6)
            events = EventAccumulator(str(path / "tensorboard"))
            events.Reload()

            def scalars(tag):
                return [(event.step, event.value) for event in events.Scalars(tag)]

            self.assertEqual(scalars("Train/mean_reward"), [(4, -4.0), (6, -1.0)])
            self.assertEqual(scalars("Train/mean_episode_length"), [(4, 2.0), (6, 1.0)])
            self.assertEqual(scalars("Reward/episode/test_component_sum"), [(4, -4.0), (6, -1.0)])
            self.assertEqual(scalars("Episode/termination/timeout_rate"), [(4, 1.0), (6, 0.0)])
            self.assertEqual(scalars("Episode/termination/terminated_rate"), [(4, 0.0), (6, 1.0)])
            self.assertEqual(scalars("Reward/total_step_mean"), [(2, -1.5), (4, -3.5), (6, -2.0)])
            self.assertEqual(scalars("Policy/action_norm_mean"), [(2, 3.0), (4, 3.0), (6, 3.0)])
            self.assertEqual(scalars("Loss/policy_loss"), [(4, 1.25)])
            self.assertEqual(scalars("Reward/replay/penalty_slippage_weighted_step_mean"), [(4, -1.0)])
            self.assertAlmostEqual(scalars("Metrics/Task/tracking/emd")[0][1], 0.2)
            self.assertNotIn("Loss/forward_backward_loss", events.Tags()["scalars"])
            self.assertNotIn("Metrics/Task/tracking/motion_id", events.Tags()["scalars"])
            rows = [json.loads(line) for line in (path / "metrics" / "scalars.jsonl").read_text().splitlines()]
            self.assertEqual([row["env_steps"] for row in rows], [2, 4, 4, 6])
            self.assertEqual([row["source"] for row in rows], ["train", "train", "evaluation", "train"])
