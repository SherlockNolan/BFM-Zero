"""Compare state-reward and trajectory-reward prompts with a frozen G1 actor."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

from ..g1_bfm_zero_getup.evaluate import DEFAULT_ACTOR, DEFAULT_ASSETS, ROOT
from ..g1_bfm_zero_getup.rollout import GetUpEpisode
from ..g1_bfm_zero_getup.simulation import G1Simulation, POSE_AXES
from .shaping import Prompt, PromptSchedule, Quality, get_prompts, intermediate_prompts, observed_orientation, sequence_prompts


COUNT_FIELDS = (
    "no_headstand_success", "hand_assisted", "hand_to_feet", "narrow_success",
    "hand_narrow_success", "headstand", "invalid",
)
STYLE_FIELDS = (
    "peak_low_lateral_m", "peak_low_planar_m", "peak_low_hip_rad", "peak_hand_bw",
    "wide_stance_s", "peak_root_ang_vel", "peak_nonfoot_load_bw",
)


class Actor:
    def __init__(self, path, provider, *, obs_dim=721, action_dim=29, gpu_memory_limit_mb=None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4 if provider == "cpu-batch" else 1
        opts.inter_op_num_threads = 1
        self.batched = provider in ("cuda", "cpu-batch")
        self.cuda = provider == "cuda"
        if self.batched:
            import onnx

            graph = onnx.load(path)
            for value in (*graph.graph.input, *graph.graph.output):
                dim = value.type.tensor_type.shape.dim[0]
                dim.ClearField("dim_value")
                dim.dim_param = "batch"
            graph.graph.ClearField("value_info")
            providers = ["CPUExecutionProvider"]
            if self.cuda:
                options = {"use_tf32": "0"}
                if gpu_memory_limit_mb is not None:
                    options.update(gpu_mem_limit=str(gpu_memory_limit_mb * 1024**2), arena_extend_strategy="kSameAsRequested")
                providers.insert(0, ("CUDAExecutionProvider", options))
            with tempfile.TemporaryDirectory(prefix="bfm-getup-") as tmp:
                batched_model = Path(tmp) / "actor.onnx"
                onnx.save(graph, batched_model)
                self.session = ort.InferenceSession(str(batched_model), opts, providers=providers)
            if self.cuda and self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA ONNX Runtime was requested but failed to load")
            if self.cuda and gpu_memory_limit_mb is not None:
                self.session.disable_fallback()
        else:
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "actor_obs" or inputs[0].shape[1:] != [obs_dim]:
            raise ValueError(f"Expected an actor_obs input with {obs_dim} features")
        if len(outputs) != 1 or outputs[0].name != "action" or outputs[0].shape[1:] != [action_dim]:
            raise ValueError(f"Expected an action output with {action_dim} values")

    def __call__(self, inputs):
        if self.batched or isinstance(self.session.get_inputs()[0].shape[0], str):
            return self.session.run(["action"], {"actor_obs": inputs})[0]
        return np.concatenate([self.session.run(["action"], {"actor_obs": row[None]})[0] for row in inputs])


def create_cases(model, control, evaluation, seed, per_pose, families):
    generator = G1Simulation(model, control, evaluation)
    rng = np.random.default_rng(seed)
    available = [
        (family, i, generator.settled_pose(family, rng))
        for family in POSE_AXES for i in range(per_pose)
    ]
    cases = [case for case in available if case[0] in families]
    if "upright" in families:
        cases.insert(0, ("upright", 0, generator.settled_pose("upright", rng)))
    return cases


def evaluate(model, control, config, actor, jobs, batch_size, record=False):
    rows, trajectories = [], {}
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        episodes = [GetUpEpisode(model, control, config["evaluation"], job[4]) for job in batch]
        qualities = [Quality(ep, config["style"]) for ep in episodes]
        schedules = [PromptSchedule(job[1]) for job in batch]
        if record:
            poses = [[ep.sim.data.qpos.copy()] for ep in episodes]
            scalars = [[ep.scalars()] for ep in episodes]
            quality_series = [
                [[*ep.pose.hand_load, q.lateral, q.planar, q.hip]]
                for ep, q in zip(episodes, qualities, strict=True)
            ]
        active = list(range(len(batch)))
        while active:
            inputs = []
            for i in active:
                episode = episodes[i]
                inputs.append(episode.sim.policy_input(schedules[i].latent(episode)))
            actor_input = np.concatenate(inputs)
            if actor.cuda and len(active) < batch_size:
                actor_input = np.pad(actor_input, ((0, batch_size - len(active)), (0, 0)))
            actions = actor(actor_input)[:len(active)]
            for i, action in zip(active, actions, strict=True):
                episode, quality = episodes[i], qualities[i]
                episode.advance(action)
                if not episode.invalid:
                    quality.step(episode)
                    if record:
                        poses[i].append(episode.sim.data.qpos.copy())
                        scalars[i].append(episode.scalars())
                        quality_series[i].append([*episode.pose.hand_load, quality.lateral, quality.planar, quality.hip])
            active = [i for i in active if not episodes[i].done]
        for i, (method, _, family, case, _) in enumerate(batch):
            row = episodes[i].result(method, family, case)
            row.update(qualities[i].result(episodes[i]))
            rows.append(row)
            if record:
                key = f"{method}__{family}__{case:02d}"
                trajectories[f"{key}__qpos"] = np.asarray(poses[i], dtype=np.float32)
                trajectories[f"{key}__scalars"] = np.asarray(scalars[i], dtype=np.float32)
                trajectories[f"{key}__quality"] = np.asarray(quality_series[i], dtype=np.float32)
        print(f"Rollouts {len(rows)}/{len(jobs)}", flush=True)
    return rows, trajectories


def summarize(rows):
    summaries = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        subset = [row for row in rows if row["method"] == method]
        summaries[method] = {}
        for family in ("overall", *POSE_AXES, "upright"):
            group = [r for r in subset if r["reset"] == family or (family == "overall" and r["reset"] != "upright")]
            if not group:
                continue
            success = [r for r in group if r["no_headstand_success"]]
            summaries[method][family] = {
                "episodes": len(group),
                **{field: sum(row[field] for row in group) for field in COUNT_FIELDS},
                "mean_shaped_return": float(np.mean([r["shaped_return"] for r in group])),
                "median_success_time_s": float(np.median([r["success_time_s"] for r in success])) if success else None,
                **{
                    f"median_success_{field}": float(np.median([r[field] for r in success])) if success else None
                    for field in STYLE_FIELDS
                },
            }
    return summaries


def write_results(run, rows, trajectories):
    with (run / "metrics/episodes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (run / "metrics/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if trajectories:
        np.savez_compressed(run / "trajectories.npz", **trajectories)
    for method, result in summary.items():
        if "overall" in result:
            row = result["overall"]
            print(
                f"{method}: safe={row['no_headstand_success']}/{row['episodes']} "
                f"narrow={row['narrow_success']} hand+narrow={row['hand_narrow_success']} "
                f"J={row['mean_shaped_return']:.2f}",
                flush=True,
            )


def load_config(path):
    cfg = yaml.safe_load(path.read_text())
    if isinstance(cfg["evaluation"], str):
        cfg["evaluation"] = yaml.safe_load((ROOT / cfg["evaluation"]).read_text())
    return cfg


def create_run(args, config):
    now = datetime.now(timezone.utc)
    run = args.output or ROOT / "outputs/g1_bfm_zero_getup_shaping" / f"{now:%Y%m%dT%H%M%SZ}_seed{args.seed}_{uuid4().hex[:8]}"
    (run / "metrics").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    meta = {
        "start_utc": now.isoformat(), "seed": args.seed, "cases_per_pose": args.cases_per_pose,
        "batch_size": args.batch_size,
        "actor": str(args.actor.resolve()), "actor_sha256": hashlib.sha256(args.actor.read_bytes()).hexdigest(),
        "assets": str(args.assets.resolve()), "backend": args.provider,
        "mujoco": mj.__version__, "onnxruntime": ort.__version__,
        "quality_columns": ["left_hand_bw", "right_hand_bw", "lateral_foot_span_m", "planar_foot_span_m", "max_abs_hip_roll_rad"],
    }
    if getattr(args, "prompts", None):
        meta["prompt_source"] = str(args.prompts.resolve())
        meta["prompt_sha256"] = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    (run / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Run {run}", flush=True)
    return run


def load_scene(assets, evaluation):
    model = mj.MjModel.from_xml_path(str(assets / "bfm_zero_inference_code/g1_for_reward_inference.xml"))
    model.opt.timestep = evaluation["physics_dt"]
    control = yaml.safe_load((assets / "deploy_policy.yaml").read_text())
    return model, control


def save_prompts(path, prompts):
    arrays = {}
    for name, prompt in prompts.items():
        arrays[f"{name}__stand"] = prompt.stand
        if prompt.early is not None:
            arrays[f"{name}__early"] = prompt.early
            arrays[f"{name}__switch"] = np.asarray([prompt.switch_seconds, prompt.switch_height])
        if prompt.middle is not None:
            arrays[f"{name}__middle"] = prompt.middle
            arrays[f"{name}__middle_switch"] = np.asarray([prompt.middle_seconds, prompt.middle_height])
    np.savez(path, **arrays)


def prompt_jobs(model, prompts, cases):
    data = mj.MjData(model)
    torso_id = model.body("torso_link").id
    for family, i, qpos in cases:
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        observed = observed_orientation(data.xmat[torso_id, 6:9])
        for name, prompt in prompts.items():
            if ":" not in name:
                yield name, prompts.get(f"{name}:{observed}", prompt), family, i, qpos


def read_prompts(path):
    with np.load(path) as arrays:
        return {
            key.removesuffix("__stand"): Prompt(
                arrays[key], arrays.get(key.replace("__stand", "__early")),
                *arrays.get(key.replace("__stand", "__switch"), (0.0, 0.46)),
                arrays.get(key.replace("__stand", "__middle")),
                *arrays.get(key.replace("__stand", "__middle_switch"), (0.0, 0.54)),
            )
            for key in arrays.files if key.endswith("__stand")
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/sweep.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=4071)
    parser.add_argument("--cases-per-pose", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--families", nargs="+", choices=(*POSE_AXES, "upright"), default=list(POSE_AXES))
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--intermediate", action="store_true", help="Probe compact hand-support and crouch prompts")
    parser.add_argument("--sequence", action="store_true", help="Compose low and intermediate prompts before standing")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if min(args.cases_per_pose, args.batch_size) < 1:
        parser.error("cases per pose and batch size must be positive")
    config = load_config(args.config)
    model, control = load_scene(args.assets, config["evaluation"])
    cases = create_cases(model, control, config["evaluation"], args.seed, args.cases_per_pose, args.families)
    prompts = read_prompts(args.prompts) if args.prompts else get_prompts(args.assets, config["evaluation"], config["prompt_sweep"])
    if args.intermediate or args.sequence:
        prompts = intermediate_prompts(
            args.assets, model, prompts["getup_reward"].stand, config["prompt_sweep"]["intermediate"],
        )
    if args.sequence:
        prompts = sequence_prompts(prompts, config["prompt_sweep"]["intermediate"])
    if args.methods:
        missing = set(args.methods) - set(prompts)
        if missing:
            parser.error(f"Unknown prompts {sorted(missing)}")
        prompts = {name: prompt for name, prompt in prompts.items() if name.partition(":")[0] in args.methods}
    run = create_run(args, config)
    save_prompts(run / "latents.npz", prompts)
    actor = Actor(args.actor, args.provider)
    jobs = list(prompt_jobs(model, prompts, cases))
    rows, traces = evaluate(model, control, config, actor, jobs, args.batch_size, args.record)
    write_results(run, rows, traces)


if __name__ == "__main__":
    main()
