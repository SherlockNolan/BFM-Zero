"""Restore an official Q1 run and preserve its checkpoint as the parent."""

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .records import file_identity


@dataclass(frozen=True)
class Resume:
    source_run: Path
    checkpoint: Path
    environment_steps: int
    learner_updates: int
    requested_environment_steps: int
    robot_usd_override: Path | None = None

    def provenance(self):
        result = {
            "source_run": str(self.source_run),
            "checkpoint": str(self.checkpoint),
            "environment_steps": self.environment_steps,
            "learner_updates": self.learner_updates,
            "requested_environment_steps": self.requested_environment_steps,
            "restored": ["model", "optimizers", "online_replay", "environment_step"],
            "reset": ["simulator_state", "rng_state", "rollout_context", "expert_priorities", "latent_sample_buffer"],
        }
        if self.robot_usd_override is not None:
            result["robot_usd_override"] = str(self.robot_usd_override)
        return result


def _replace_robot_usd(overrides, usd):
    prefix = "robot.asset.usd_file="
    if sum(value.startswith(prefix) for value in overrides) != 1:
        raise ValueError("The saved Q1 recipe must have one explicit robot USD.")
    return [f"{prefix}{usd}" if value.startswith(prefix) else value for value in overrides]


def resumed_budget(start, target, *, num_envs, seed_steps, update_every, updates_per_tick):
    if target <= start:
        raise ValueError(f"An environment-step target must exceed the checkpoint step ({start}).")
    vectors = (target - start + num_envs - 1) // num_envs
    cadence = (update_every + num_envs - 1) // num_envs
    first_update = max(cadence, (seed_steps - start) // num_envs + 1)
    ticks = max(0, (vectors - 1 - first_update) // cadence + 1)
    return start + vectors * num_envs, ticks * updates_per_tick


def _learner_count(source_run, status):
    if "learner_updates" in status:
        return int(status["learner_updates"])
    with (source_run / "metrics" / "scalars.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["env_steps"] == status["time"] and "Perf/learner_updates" in row["scalars"]:
                return int(row["scalars"]["Perf/learner_updates"])
    raise ValueError("The source checkpoint has no matching learner update count.")


def load_resume_recipe(args):
    from humanoidverse.train import TrainConfig, checkpoint_path, validate_resume_config

    source_run = args.resume.resolve(strict=True)
    checkpoint = checkpoint_path(source_run).resolve(strict=True)
    metadata = json.loads((source_run / "metadata.json").read_text())
    if metadata["status"] == "running":
        raise ValueError(f"Source run is still running and may replace its checkpoint: {source_run}")
    status = json.loads((checkpoint / "train_status.json").read_text())
    if status.get("replay_format") != "explicit_successor_v1":
        raise ValueError("Expected a checkpoint with explicit replay successors.")
    for name in ("model/model.safetensors", "optimizers.pth", "buffers/train/buffer.hdf5", "buffers/train/config.json"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)

    preset = source_run / "config.json"
    cfg = TrainConfig.model_validate_json(preset.read_text())
    if cfg.agent.name != "FBcprAuxAgent" or cfg.agent.model.archi.z_dim != 256:
        raise ValueError("Expected the Q1 FB-CPR-Aux model with z_dim=256.")
    usd = args.robot_usd.resolve(strict=True) if args.robot_usd is not None else None
    restored = Resume(source_run, checkpoint, status["time"], _learner_count(source_run, status), args.env_steps, usd)
    step_limit, new_updates = resumed_budget(
        restored.environment_steps, args.env_steps, num_envs=cfg.online_parallel_envs,
        seed_steps=cfg.num_seed_steps, update_every=cfg.update_agent_every, updates_per_tick=cfg.num_agent_updates,
    )
    env = cfg.env.model_copy(update={"device": args.device or cfg.env.device})
    cfg = cfg.model_copy(update={"env": env, "num_env_steps": step_limit})
    validate_resume_config(source_run, cfg)

    resources = {key: file_identity(Path(value["path"])) for key, value in metadata["resources"].items()}
    for key, value in resources.items():
        if value["sha256"] != metadata["resources"][key]["sha256"]:
            raise ValueError(f"Source training resource changed: {value['path']}")
    if usd is not None:
        # Validate the original recipe first and preserve the source USD and its layers.
        overrides = _replace_robot_usd(cfg.env.hydra_overrides, usd)
        cfg = cfg.model_copy(update={"env": cfg.env.model_copy(update={"hydra_overrides": overrides})})
        resources["parent_robot_usd"] = resources["robot_usd"]
        resources["robot_usd"] = file_identity(usd)
        for layer in sorted((usd.parent / "configuration").glob("*.usd*")):
            resources[f"resume_usd_layer/{layer.name}"] = file_identity(layer)
    return cfg, preset, restored.learner_updates + new_updates, resources, restored


def stage_checkpoint(restored, run):
    """Copy and hash the parent state in one pass, then publish it atomically."""
    identities = {}

    def copy_file(source, destination):
        digest = hashlib.sha256()
        with open(source, "rb") as input_stream, open(destination, "xb") as output_stream:
            for block in iter(lambda: input_stream.read(8 * 1024 * 1024), b""):
                output_stream.write(block)
                digest.update(block)
        shutil.copystat(source, destination)
        identities[str(Path(source).relative_to(restored.checkpoint))] = {
            "bytes": Path(destination).stat().st_size,
            "sha256": digest.hexdigest(),
        }

    with tempfile.TemporaryDirectory(prefix=".resume-", dir=run) as temp:
        staging = Path(temp) / "checkpoint"
        shutil.copytree(restored.checkpoint, staging, copy_function=copy_file)
        source_config = restored.source_run / "config.json"
        staged_config = run / "config.json"
        if restored.robot_usd_override is None:
            shutil.copyfile(source_config, staged_config)
        else:
            values = json.loads(source_config.read_text())
            env = values["env"]
            env["hydra_overrides"] = _replace_robot_usd(env["hydra_overrides"], restored.robot_usd_override)
            staged_config.write_text(json.dumps(values, indent=4) + "\n")
        staging.replace(run / "checkpoint")
    return identities
