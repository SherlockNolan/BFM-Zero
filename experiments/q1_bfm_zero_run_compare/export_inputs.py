"""Export the saved SMP Forward actor and Q1 expert clips for CPU MuJoCo."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from rsl_rl.models.mlp_model import MLPModel
from smp.pretrain.q1_motion import Q1_JOINT_NAMES
from tensordict import TensorDict


def fingerprint(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256")
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def export_smp(checkpoint, output):
    run = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    env_path, agent_path = (run / f"params/{kind}.yaml" for kind in ("env", "agent"))
    env = yaml.load(env_path.read_text(), Loader=yaml.BaseLoader)
    config = yaml.load(agent_path.read_text(), Loader=yaml.BaseLoader)
    robot = env["scene"]["entities"]["robot"]
    actor_cfg = config["actor"]
    terms = env["observations"]["actor"]["terms"]
    expected = ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command")
    if tuple(terms) != expected or any(t["scale"] != "null" for t in terms.values()):
        raise ValueError("Expected the original SMP Forward 80-column observation layout")
    if actor_cfg["class_name"] != "MLPModel" or actor_cfg["activation"] != "elu" or actor_cfg["obs_normalization"] != "true":
        raise ValueError("Expected the saved normalized ELU MLP")
    if config["clip_actions"] != "null" or env["actions"]["joint_pos"]["clip"] != "null":
        raise ValueError("The SMP comparator expects the saved unclipped joint position action")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    params = ckpt["actor_state_dict"]
    random = torch.Generator().manual_seed(58378)
    probe = torch.randn((64, 80), generator=random)
    obs = TensorDict({"actor": probe}, batch_size=[len(probe)])
    actor = MLPModel(
        obs, {"actor": ["actor"]}, "actor", len(Q1_JOINT_NAMES),
        hidden_dims=[int(v) for v in actor_cfg["hidden_dims"]], activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar", "learn_std": False},
    )
    actor.load_state_dict(params, strict=True)
    actor.eval()
    with torch.inference_mode():
        expected_action = actor(obs).numpy()
    arrays = {}
    for key, value in params.items():
        if re.fullmatch(r"mlp\.[0246]\.(weight|bias)", key):
            arrays[key] = value.numpy()
    arrays["mean"] = params["obs_normalizer._mean"].numpy()
    arrays["std"] = params["obs_normalizer._std"].numpy()
    arrays["test_obs"] = probe.numpy()
    arrays["test_action"] = expected_action
    arrays["eps"] = float(actor.obs_normalizer.eps)
    np.savez_compressed(output / "smp_actor.npz", **arrays)

    names = tuple(Q1_JOINT_NAMES)
    home = np.zeros(len(names))
    for pattern, value in robot["init_state"]["joint_pos"].items():
        for i, name in enumerate(names):
            if re.fullmatch(pattern, name):
                home[i] = float(value)
    actuator_cfg = {}
    for act in robot["articulation"]["actuators"]:
        for name in act["target_names_expr"]:
            actuator_cfg[name] = act
    actions = env["actions"]["joint_pos"]
    if actions["use_default_offset"] != "true" or actions["offset"] != "0.0":
        raise ValueError("Expected the SMP actor's nominal joint offset convention")
    imu_sites = [terms[name]["params"]["sensor_name"] for name in ("base_lin_vel", "base_ang_vel")]
    if imu_sites != ["robot/imu_lin_vel", "robot/imu_ang_vel"]:
        raise ValueError("Expected local linear velocity and gyro at the pelvis IMU")
    return {
        "checkpoint": fingerprint(checkpoint), "environment": fingerprint(env_path), "agent": fingerprint(agent_path),
        "iteration": int(ckpt["iter"]), "joint_names": names, "default_joint_pos": home.tolist(),
        "action_scale": float(actions["scale"]), "initial_height_m": float(robot["init_state"]["pos"][2]),
        "joint_kp": {name: float(actuator_cfg[name]["stiffness"]) for name in names},
        "joint_kd": {name: float(actuator_cfg[name]["damping"]) for name in names},
        "effort_limits": [float(actuator_cfg[name]["effort_limit"]) for name in names],
        "obs_normalizer_eps": float(actor.obs_normalizer.eps),
    }


def export_motions(path, output):
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    names = manifest["skeleton"]["joint_names"]
    groups = joblib.load(path)
    clips = sorted(name for name in groups if re.fullmatch(r"run[12]_subject[1-5]", name))
    if "run1_subject2" not in clips:
        raise ValueError("The expert dataset must include the Q1 run1_subject2 track")
    arrays = {}
    entries = {}
    for name in clips:
        clip = groups[name]
        root = np.asarray(clip["root_trans_offset"], dtype=np.float32)
        quat = np.asarray(clip["root_rot"], dtype=np.float32)
        joints = np.asarray(clip["dof"], dtype=np.float32)
        qpos = np.concatenate((root, quat[:, [3, 0, 1, 2]], joints), axis=1)
        if qpos.shape != (len(root), 29) or not np.isfinite(qpos).all():
            raise ValueError(f"Invalid Q1 motion {name}")
        arrays[name] = qpos
        entries[name] = {"fps": float(clip["fps"]), "frames": len(qpos)}
    np.savez_compressed(output / "motions.npz", **arrays)
    return {"dataset": fingerprint(path), "dataset_manifest": fingerprint(manifest_path), "clips": entries,
            "joint_names": names, "body_names": manifest["skeleton"]["body_names"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "smp": export_smp(args.checkpoint, args.output),
        "reference": export_motions(args.motions, args.output),
    }
    (args.output / "inputs.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Exported SMP Forward {result['smp']['iteration']} and {len(result['reference']['clips'])} run clips", flush=True)


if __name__ == "__main__":
    main()
