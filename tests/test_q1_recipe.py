import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bfm_zero_q1.recipe import environment_budget, load_recipe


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
