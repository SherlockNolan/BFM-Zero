"""Run the official BFM-Zero Workspace with a Q1 embodiment and run records."""

import argparse
import json
import os
import signal
import sys
from contextlib import redirect_stdout
from pathlib import Path

import yaml

from .recipe import load_recipe
from .records import file_identity, interrupt, record_run, save_json
from .resume import load_resume_recipe, stage_checkpoint


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=Path, help="Q1 expert PKL in HumanoidVerse format")
    parser.add_argument("--robot-usd", type=Path, help="Q1 USD asset, optionally replacing the saved asset on resume")
    parser.add_argument("--device")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int, help="Total agent.update calls from fresh initialization")
    parser.add_argument("--resume", type=Path, help="Managed Q1 run directory containing a complete checkpoint")
    parser.add_argument("--env-steps", type=int, help="Cumulative environment-step target for resumed training")
    parser.add_argument("--outputs", type=Path, default=root / "outputs")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device is not None and not args.device.startswith("cuda:"):
        parser.error("The official Isaac Sim recipe requires a CUDA device")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("The official trainer uses a single process")
    # Upstream Hydra and the launcher both resolve paths relative to the repo.
    os.chdir(root)
    resumed = None
    if args.resume is not None:
        if args.env_steps is None or args.smoke or any(
            value is not None for value in (args.config, args.motion_file, args.num_envs, args.seed, args.updates)
        ):
            parser.error("--resume requires --env-steps and uses the saved recipe.")
        cfg, preset, updates, resources, resumed = load_resume_recipe(args)
    else:
        if args.env_steps is not None or args.motion_file is None or args.robot_usd is None:
            parser.error("Fresh training requires --motion-file and --robot-usd. Use --env-steps with --resume.")
        if args.config is None:
            variant = "smoke.yaml" if args.smoke else "train.yaml"
            args.config = root / "experiments" / "q1_bfm_zero" / "configs" / variant
        if args.smoke and args.updates is not None:
            parser.error("The smoke preset has a fixed budget. Select a separate config for a custom check.")
        args.device = args.device or "cuda:0"
        cfg, preset, updates, usd, motions = load_recipe(root, args)
        resources = {
            "robot_usd": file_identity(usd), "expert_motions": file_identity(motions),
            **{f"usd_layer/{p.name}": file_identity(p) for p in sorted((usd.parent / "configuration").glob("*.usd*"))},
        }
        if (manifest := motions.parent / "manifest.json").is_file():
            resources["expert_manifest"] = file_identity(manifest)

    snapshot = {"learner_updates": updates, "trainer": cfg.model_dump(mode="json")}
    if resumed is not None:
        snapshot["resume"] = resumed.provenance()
    if args.validate_only:
        runs_dir = "_checks" if args.smoke else "q1_bfm_zero"
        snapshot["trainer"]["work_dir"] = str(args.outputs.resolve() / runs_dir / "<run_id>")
        print(yaml.safe_dump({**snapshot, "resources": resources}))
        return

    with record_run(
        root, outputs=args.outputs.resolve(), preset=preset, seed=cfg.seed, device=cfg.env.device,
        smoke=args.smoke, resources=resources, argv=sys.argv.copy(),
    ) as (run, metadata):
        cfg = cfg.model_copy(update={"work_dir": str(run)})
        snapshot["trainer"]["work_dir"] = str(run)
        config_path = run / "config.yaml"
        config_path.write_text(yaml.safe_dump(snapshot, sort_keys=False))
        start_updates = 0
        if resumed is not None:
            metadata.update(operation="resume", resume=resumed.provenance())
            save_json(run / "metadata.json", metadata)
            print(f"[resume] Staging checkpoint from {resumed.checkpoint}", flush=True)
            metadata["resume"]["files"] = stage_checkpoint(resumed, run)
            save_json(run / "metadata.json", metadata)
            print(f"[resume] Checkpoint staged at {resumed.environment_steps} environment steps", flush=True)
            start_updates = resumed.learner_updates
        _train(cfg, run, args.smoke, snapshot, config_path, metadata, start_updates=start_updates)


def _train(cfg, run, smoke, snapshot, config_path, metadata, *, start_updates=0):
    import torch
    from omegaconf import OmegaConf
    from humanoidverse.train import Workspace
    from .monitoring import TrainingMonitor

    original_argv = sys.argv
    # The native FB model uses the current CUDA device for its `cuda` setting.
    torch.cuda.set_device(torch.device(cfg.env.device))
    properties = torch.cuda.get_device_properties(cfg.env.device)
    metadata["gpu"] = {"name": properties.name, "total_memory": properties.total_memory}
    save_json(run / "metadata.json", metadata)

    with TrainingMonitor(run) as monitor:
        monitor.learner_updates = start_updates
        try:
            # Only forward Isaac's device flag to the simulator startup parser.
            sys.argv = original_argv[:1] + ["--device", cfg.env.device]
            with redirect_stdout(sys.stdout):
                workspace = Workspace(cfg, monitor=monitor)
        finally:
            sys.argv = original_argv
            signal.signal(signal.SIGTERM, interrupt)
        if workspace.action_dim != 22:
            raise RuntimeError(f"Q1 requires 22 joint actions, got {workspace.action_dim}")
        snapshot["environment"] = OmegaConf.to_container(workspace.train_env._env.config, resolve=True)
        config_path.write_text(yaml.safe_dump(snapshot, sort_keys=False))
        print(
            f"[recipe] FB-CPR-Aux z=256 action_dim=22 envs={cfg.online_parallel_envs} "
            f"updates={snapshot['learner_updates']} env_steps={cfg.num_env_steps}",
            flush=True,
        )
        workspace.train()
    if smoke:
        _verify_smoke(run, cfg.num_env_steps, snapshot["learner_updates"])


def _verify_smoke(run, expected_steps, expected_updates):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    checkpoint = run / "checkpoint" / "train_status.json"
    if not checkpoint.is_file():
        raise RuntimeError("Smoke finished without the native checkpoint.")
    if json.loads(checkpoint.read_text())["time"] != expected_steps:
        raise RuntimeError("Smoke checkpoint was saved at the wrong environment step.")
    events = EventAccumulator(str(run / "tensorboard"))
    events.Reload()
    scalars = events.Tags()["scalars"]
    if not any(tag.startswith("Loss/") for tag in scalars):
        raise RuntimeError(f"Smoke needs native learner losses in TensorBoard, found {scalars}")
    counts = events.Scalars("Perf/learner_updates")
    if not counts or counts[-1].step != expected_steps or counts[-1].value != expected_updates:
        raise RuntimeError("The learner counter does not match the smoke budget.")
    save_json(run / "metrics" / "tensorboard_check.json", {
        "status": "passed", "environment_steps": expected_steps, "learner_updates": expected_updates,
        "scalar_tags": sorted(scalars),
    })
    print(f"[smoke] Native checkpoint and {len(scalars)} TensorBoard tags verified.", flush=True)
