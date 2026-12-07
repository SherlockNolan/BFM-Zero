import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bfm_zero_q1.recipe import environment_budget, load_recipe
from bfm_zero_q1.resume import resumed_budget, stage_checkpoint


class OnlineBudgetTests(unittest.TestCase):
    def test_fresh_paper_schedule(self):
        self.assertEqual(
            environment_budget(100_000, num_envs=1024, seed_steps=10_240, update_every=1024, updates_per_tick=16),
            6_411_264,
        )

    def test_q1_4096_recipe_on_mole_gpu(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            usd = Path(folder) / "q1.usd"
            motions = Path(folder) / "expert.pkl"
            usd.touch()
            motions.touch()
            args = SimpleNamespace(
                config=root / "experiments/q1_bfm_zero/configs/train.yaml", robot_usd=usd, motion_file=motions,
                seed=None, num_envs=None, device="cuda:2", updates=None,
            )
            cfg, _, updates, _, _ = load_recipe(root, args)
        self.assertEqual((cfg.online_parallel_envs, updates, cfg.num_env_steps), (4096, 100_000, 25_645_056))
        self.assertEqual((cfg.env.device, cfg.agent.model.device), ("cuda:2", "cuda"))

    def test_strict_seed_boundary_and_vectorized_timer(self):
        self.assertEqual(
            environment_budget(3, num_envs=8, seed_steps=80, update_every=10, updates_per_tick=1),
            128,
        )

    def test_resume_counts_atomic_vector_steps_and_skips_initial_update(self):
        self.assertEqual(
            resumed_budget(25_645_056, 200_000_000, num_envs=4096, seed_steps=40_960, update_every=4096, updates_per_tick=16),
            (200_003_584, 681_072),
        )

    def test_staging_keeps_resume_payload_independent_of_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent = root / "parent"
            checkpoint = parent / "checkpoint"
            checkpoint.mkdir(parents=True)
            (parent / "config.json").write_text("{}")
            original = checkpoint / "train_status.json"
            original.write_text('{"time": 120}')
            run = root / "resume"
            run.mkdir()
            copied = stage_checkpoint(SimpleNamespace(source_run=parent, checkpoint=checkpoint), run)
            self.assertEqual(copied["train_status.json"]["bytes"], original.stat().st_size)
            self.assertEqual((run / "config.json").read_text(), "{}")
            replica = run / "checkpoint" / "train_status.json"
            self.assertEqual(replica.read_text(), original.read_text())
            replica.write_text('{"time": 128}')
            self.assertEqual(original.read_text(), '{"time": 120}')
