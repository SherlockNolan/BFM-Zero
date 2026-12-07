"""Compose an embodiment and budget on top of the official default trainer."""

from pathlib import Path

import yaml


def environment_budget(
    learner_updates: int, *, num_envs: int, seed_steps: int, update_every: int, updates_per_tick: int
) -> int:
    """Count the transitions consumed by a fresh official online learner."""
    if min(learner_updates, num_envs, update_every, updates_per_tick) <= 0 or seed_steps < 0:
        raise ValueError("Training budget parameters must be positive and seed_steps nonnegative")
    if learner_updates % updates_per_tick:
        raise ValueError(f"learner_updates must be divisible by {updates_per_tick}")
    # The learner runs only when t > seed_steps and the environment-step timer is due.
    cadence = ((update_every + num_envs - 1) // num_envs) * num_envs
    first = max((seed_steps // num_envs + 1) * num_envs, cadence)
    batches = learner_updates // updates_per_tick
    return first + (batches - 1) * cadence + num_envs


def load_recipe(root: Path, args):
    from humanoidverse.train import TrainConfig, default_train_config

    path = args.config.resolve(strict=True)
    choice = yaml.safe_load(path.read_text())
    algorithm = yaml.safe_load((root / choice["algorithm"]).read_text())
    if algorithm["factory"] != "humanoidverse.train:default_train_config":
        raise ValueError("Q1 requires the official FB-CPR-Aux recipe")
    usd = args.robot_usd.resolve(strict=True)
    motions = args.motion_file.resolve(strict=True)
    motion_assets = (root / "assets" / "robots" / "q1").resolve(strict=True)

    values = default_train_config().model_dump(mode="python")
    values.update(choice.get("trainer", {}))
    if args.seed is not None:
        values["seed"] = args.seed
    if args.num_envs is not None:
        values["online_parallel_envs"] = args.num_envs
    env = values["env"]
    env.update(choice.get("environment", {}))
    env["device"] = args.device
    env["single_gpu"] = True
    env["lafan_tail_path"] = str(motions)
    env["hydra_overrides"] = [item for item in env["hydra_overrides"] if not item.startswith("robot=")]
    env["hydra_overrides"] = [
        f"robot={choice['robot']}", *env["hydra_overrides"],
        f"robot.asset.usd_file={usd}", f"robot.motion.asset.assetRoot={motion_assets}",
    ]

    agent = values["agent"]
    changes = choice.get("agent", {})
    agent["train"].update(changes.get("train", {}))
    agent.update({key: value for key, value in changes.items() if key != "train"})
    if agent["name"] != "FBcprAuxAgent" or agent["model"]["archi"]["z_dim"] != 256:
        raise ValueError("Expected the official actor and FB-CPR-Aux with z_dim=256")
    for evaluation in values["evaluations"]:
        evaluation["num_envs"] = values["online_parallel_envs"]

    updates = args.updates if args.updates is not None else choice["learner_updates"]
    values["num_env_steps"] = environment_budget(
        updates, num_envs=values["online_parallel_envs"], seed_steps=values["num_seed_steps"],
        update_every=values["update_agent_every"], updates_per_tick=values["num_agent_updates"],
    )
    return TrainConfig.model_validate(values), path, updates, usd, motions
