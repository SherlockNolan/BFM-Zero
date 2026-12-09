"""Check or train Q1 residual steering with the SMP mjlab environment."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from smp.rl.output import OutputRunner
from smp.rl.rl_cfg import q1_smp_ppo_runner_cfg

from bfm_zero_q1.records import file_identity, save_json, utc_now
from bfm_zero_q1.residual_steer import environment_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE = ROOT / "experiments/q1_bfm_zero_residual_steer/configs/train.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_RECIPE, type=Path)
    parser.add_argument("--actor-export", required=True, type=Path)
    parser.add_argument("--movement-latents", required=True, type=Path)
    parser.add_argument("--turn-latents", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check-envs", type=int)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Restore PPO from a saved checkpoint")
    parser.add_argument("--total-iterations", type=int, help="Total budget including completed iterations")
    args = parser.parse_args()
    if args.train and (args.run_dir is None or args.check_envs is not None):
        parser.error("--train requires --run-dir and uses the recipe's parallelism")
    if (args.resume is not None or args.total_iterations is not None) and not args.train:
        parser.error("--resume and --total-iterations require --train")

    torch.set_num_threads(2)
    configure_torch_backends()
    recipe = yaml.safe_load(args.config.read_text())
    if args.total_iterations is not None:
        recipe["iterations"] = args.total_iterations
    if recipe["iterations"] <= 0:
        parser.error("The total iteration budget must be positive")
    torch.manual_seed(recipe["seed"])
    export = args.actor_export.resolve()
    paths = {"actor": export / "actor.onnx", "control": export / "deploy_policy.yaml",
             "movement": args.movement_latents.resolve(), "turn": args.turn_latents.resolve(),
             "prior": args.prior.resolve()}
    source = json.loads((export / "manifest.json").read_text())
    files = {key: file_identity(path) for key, path in paths.items()}
    for key in ("actor", "control"):
        if files[key]["sha256"] != source["sha256"][paths[key].name]:
            raise ValueError(f"The chosen {key} file does not match the actor's export manifest")
    if source["train_status"]["learner_updates"] != 512528:
        raise ValueError("Expected the confirmed 512,528-update export")

    checkpoint = args.resume.resolve(strict=True) if args.resume is not None else None
    if checkpoint is not None:
        source_run = checkpoint.parent.parent
        original = yaml.safe_load((source_run / "config.yaml").read_text())
        if {k: v for k, v in original["recipe"].items() if k != "iterations"} != {
            k: v for k, v in recipe.items() if k != "iterations"
        }:
            raise ValueError("Resume must use the checkpoint's steering and PPO recipe")
        if {k: v["sha256"] for k, v in original["assets"].items()} != {
            k: v["sha256"] for k, v in files.items()
        }:
            raise ValueError("The frozen actor, prior or latent tables differ from the checkpoint's run")

    num_envs = args.check_envs or recipe["num_envs"]
    control = yaml.safe_load(paths["control"].read_text())
    cfg = environment_config(recipe, paths, control, num_envs)
    setup = {
        "status": "starting", "mode": "PPO training" if args.train else "preflight", "start_utc": utc_now().isoformat(),
        "device": args.device, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "actor_train_status": source["train_status"], "assets": files, "num_envs": num_envs,
        "control_dt": cfg.decimation * cfg.sim.mujoco.timestep,
    }
    setup["total_iterations"] = recipe["iterations"]
    if checkpoint is not None:
        setup["resume_checkpoint"] = file_identity(checkpoint)
    print(json.dumps(setup), flush=True)
    agent = q1_smp_ppo_runner_cfg()
    agent.experiment_name = "q1_bfm_zero_residual_steer"
    agent.run_name = "residual_steer"
    agent.seed = recipe["seed"]
    agent.num_steps_per_env = recipe["steps_per_env"]
    agent.max_iterations = recipe["iterations"]
    agent.save_interval = recipe["save_interval"]
    agent.algorithm.learning_rate = recipe["learning_rate"]
    agent.actor.distribution_cfg["init_std"] = recipe["residual_std"]
    agent.clip_actions = None
    agent.logger, agent.upload_model = "tensorboard", False
    run = args.run_dir
    if run:
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.yaml").write_text(yaml.safe_dump({"recipe": recipe, "ppo": asdict(agent), "assets": files},
                                                      sort_keys=False))
        save_json(run / "metadata.json", setup)

    try:
        env = ManagerBasedRlEnv(cfg, device=args.device)
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        action = env.action_manager.get_term("latent")
        if args.train:
            runner = OutputRunner(wrapper, asdict(agent), str(run), device=args.device)
            if checkpoint is None:
                # Start at the fixed prompt with standard random hidden layers.
                output_layer = runner.alg._raw_actor.mlp[-1]
                with torch.no_grad():
                    output_layer.weight.zero_()
                    output_layer.bias.zero_()
            else:
                runner.load(str(checkpoint), map_location=args.device)
                # Saved iteration indices are zero-based and refer to finished updates.
                runner.current_learning_iteration += 1
                runner.alg.learning_rate = float(runner.alg.optimizer.param_groups[0]["lr"])
                runner.logger.tot_timesteps = runner.current_learning_iteration * num_envs * agent.num_steps_per_env
            first_iteration = runner.current_learning_iteration
            remaining = agent.max_iterations - first_iteration
            if remaining <= 0:
                raise ValueError(f"Checkpoint already completed {first_iteration} iterations")
            setup["completed_iterations_at_start"] = first_iteration
            setup["remaining_iterations_at_start"] = remaining
            print(f"[PPO] first_iteration={first_iteration} remaining={remaining} "
                  f"total={agent.max_iterations} learning_rate={runner.alg.learning_rate:.8g}", flush=True)
            save_json(run / "metadata.json", {**setup, "status": "running"})
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
            save_json(run / "metadata.json", {**setup, "status": "complete", "finished_at": utc_now().isoformat()})
        else:
            wrapper.reset()
            generator = torch.Generator(device=args.device).manual_seed(recipe["seed"])
            device = torch.device(args.device)
            minimum_free = None
            with torch.inference_mode():
                for _ in range(agent.num_steps_per_env):
                    residual = recipe["residual_std"] * torch.randn(
                        (num_envs, 256), device=device, generator=generator)
                    obs, reward, done, _ = wrapper.step(residual)
                    if not (torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
                            and torch.isfinite(action.targets).all()
                            and torch.allclose(action.latent.norm(dim=-1),
                                               torch.full((num_envs,), 16., device=device), atol=1e-4)
                            and (action.residual_norm <= recipe["max_residual_norm"] + 1e-5).all()):
                        raise RuntimeError("Preflight produced invalid observations, rewards, targets or latents")
                    if device.type == "cuda":
                        free, _ = torch.cuda.mem_get_info(device)
                        minimum_free = free if minimum_free is None else min(minimum_free, free)
            summary = {**setup, "status": "passed", "steps": agent.num_steps_per_env,
                       "observations": list(obs["actor"].shape), "reward_mean": float(reward.mean()),
                       "finished_at": utc_now().isoformat(), "min_free_gpu_bytes": minimum_free}
            if run:
                save_json(run / "metadata.json", summary)
            print("[preflight] " + json.dumps(summary), flush=True)
        env.close()
    except BaseException as exc:
        if run:
            save_json(run / "metadata.json", {**setup, "status": "failed", "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
