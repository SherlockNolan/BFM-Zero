"""Export inference modules and sample the final Q1 BFM-Zero replay on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import onnxruntime as ort
from safetensors import safe_open
import torch
from torch import nn
import yaml

from humanoidverse.agents.envs.utils.gym_spaces import json_to_space
from humanoidverse.agents.fb_cpr_aux.model import FBcprAuxModelConfig


ROOT = Path(__file__).resolve().parents[2]
ROBOT = ROOT / "humanoidverse/config/robot/q1/q1_22dof.yaml"


class Actor(nn.Module):
    def __init__(self, actor, normalizer, std):
        super().__init__()
        self.actor, self.normalizer, self.std = actor, normalizer, std

    def forward(self, joined):
        state, action, history, latent = joined.split((50, 22, 288, 256), dim=-1)
        obs = dict(state=state, last_action=action, history_actor=history)
        return self.actor(self.normalizer(obs), latent, self.std).mean


class Backward(nn.Module):
    def __init__(self, backward, normalizer):
        super().__init__()
        self.backward, self.normalizer = backward, normalizer

    def forward(self, state, privileged):
        return self.backward(self.normalizer(dict(state=state, privileged_state=privileged)))


def load_modules(model_path):
    raw = json.loads((model_path / "config.json").read_text())
    cfg = FBcprAuxModelConfig(**{**raw, "device": "cpu"})
    kwargs = json.loads((model_path / "init_kwargs.json").read_text())
    obs_space = json_to_space(kwargs["obs_space"])
    if (
        {k: v.shape for k, v in obs_space.spaces.items()}
        != {"state": (50,), "last_action": (22,), "history_actor": (288,), "privileged_state": (358,)}
        or kwargs["action_dim"] != 22 or cfg.archi.z_dim != 256
    ):
        raise ValueError("The checkpoint does not have the trained Q1 observation and action contract")
    actor = cfg.archi.actor.build(obs_space, 256, 22)
    backward = cfg.archi.b.build(obs_space, 256)
    normalizer = cfg.obs_normalizer.build(obs_space)
    with safe_open(model_path / "model.safetensors", framework="pt", device="cpu") as weights:
        for prefix, module in (("_actor.", actor), ("_backward_map.", backward), ("_obs_normalizer.", normalizer)):
            module.load_state_dict({name: weights.get_tensor(prefix + name) for name in module.state_dict()}, strict=True)
            module.eval().requires_grad_(False)
    return Actor(actor, normalizer, cfg.actor_std).eval(), Backward(backward, normalizer).eval()


def sampled_replay(path, seed, batches, width):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as replay:
        a = replay["next-observation-state"]
        times = np.sort(rng.choice(a.shape[0], size=batches, replace=False))
        starts = rng.integers(a.shape[1] - width + 1, size=len(times))
        blocks = [(int(t), slice(int(e), int(e) + width)) for t, e in zip(times, starts, strict=True)]
        fields = {
            "state": "next-observation-state", "privileged": "next-observation-privileged_state",
            "qpos": "next-qpos",
        }
        if "next-qvel" in replay:
            fields["qvel"] = "next-qvel"
        result = {k: np.concatenate([replay[key][t, e] for t, e in blocks]) for k, key in fields.items()}
        t, e = blocks[0]
        e = slice(e.start, e.start + 32)
        parity = np.concatenate([
            replay["observation-state"][t, e], replay["observation-last_action"][t, e],
            replay["observation-history_actor"][t, e], replay["z"][t, e],
        ], axis=-1)
    return result, parity


def export(module, inputs, path, names, name):
    args = tuple(torch.from_numpy(x) for x in inputs)
    with torch.inference_mode():
        expected = module(*args).numpy()
        torch.onnx.export(
            module, args, str(path), input_names=list(names), output_names=[name], opset_version=17,
            dynamic_axes={key: {0: "batch"} for key in (*names, name)},
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    predicted, = session.run([name], dict(zip(names, inputs, strict=True)))
    np.testing.assert_allclose(predicted, expected, rtol=3e-4, atol=2e-4)
    return float(np.abs(predicted - expected).max())


def control_config():
    robot = yaml.safe_load(ROBOT.read_text())["robot"]
    names = robot["dof_names"]
    control = robot["control"]
    return {
        "policy_joint_names": names,
        "observation": {"policy": {
            "base_ang_vel": {"scale": 0.25},
            "dof_pos_minus_default": {"default_pos": [robot["init_state"]["default_joint_angles"][n] for n in names]},
        }},
        "joint_kp": {n: control["stiffness"][n.removeprefix("left_").removeprefix("right_").removesuffix("_joint")] for n in names},
        "joint_kd": {n: control["damping"][n.removeprefix("left_").removeprefix("right_").removesuffix("_joint")] for n in names},
        "torque_limits": robot["dof_effort_limit_list"],
        "action_rescale": control["normalize_action_to"] / control["normalize_action_from"],
        "action_limit": control["action_clip_value"],
        "action_scale": {
            n: control["action_scale"] * limit / control["stiffness"][n.removeprefix("left_").removeprefix("right_").removesuffix("_joint")]
            for n, limit in zip(names, robot["dof_effort_limit_list"], strict=True)
        },
        "history_includes_current": False,
        "clip_position_target": False,
        "hand_bodies": ["left_elbow_link", "right_elbow_link"],
        "hand_contact_min_x_m": 0.12,
        "head_contact_radius_m": 0.08,
        "armatures": robot["dof_armature_list"],
        "joint_friction": robot["dof_joint_friction_list"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--batches", type=int, default=160)
    parser.add_argument("--width", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = args.run.resolve(strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"Export directory exists at {args.output}")
    source = run / "checkpoint/model"
    replay = run / "checkpoint/buffers/train/buffer.hdf5"
    status_path = run / "checkpoint/train_status.json"
    status = status_path.read_bytes() if status_path.is_file() else None
    actor, backward = load_modules(source)
    print("Loaded actor and backward map from final checkpoint", flush=True)
    samples, parity = sampled_replay(replay, args.seed, args.batches, args.width)
    if status is not None and status_path.read_bytes() != status:
        raise RuntimeError("Checkpoint changed during export. Retry with a complete checkpoint.")
    print(f"Read {len(parity)} parity inputs and {len(samples['state'])} replay successor states", flush=True)
    with TemporaryDirectory(prefix="q1_bfm_zero_", dir=args.output.parent) as temp:
        directory = Path(temp)
        errors = {
            "actor_max_abs": export(actor, (parity,), directory / "actor.onnx", ("actor_obs",), "action"),
            "backward_max_abs": export(
                backward, (samples["state"][:32], samples["privileged"][:32]),
                directory / "backward.onnx", ("state", "privileged_state"), "embedding",
            ),
        }
        with torch.inference_mode():
            features = torch.cat([
                backward(torch.from_numpy(samples["state"][lo:lo+4096]), torch.from_numpy(samples["privileged"][lo:lo+4096]))
                for lo in range(0, len(samples["state"]), 4096)
            ]).numpy()
        successor = {key: samples[key] for key in ("privileged", "qpos", "qvel") if key in samples}
        np.savez_compressed(directory / "successor_states.npz", **successor, embedding=features)
        (directory / "deploy_policy.yaml").write_text(yaml.safe_dump(control_config(), sort_keys=False))
        manifest = {
            "checkpoint": str(source), "replay": str(replay), "inference_seed": args.seed,
            "train_status": None if status is None else json.loads(status),
            "successor_samples": len(features), "onnx_parity": errors,
            "actor_input": ["state:50", "last_action:22", "history_actor:288", "latent:256"],
            "source_model_bytes": (source / "model.safetensors").stat().st_size,
            "sha256": {f: hashlib.sha256((directory / f).read_bytes()).hexdigest()
                       for f in ("actor.onnx", "backward.onnx", "successor_states.npz", "deploy_policy.yaml")},
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(args.output)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
