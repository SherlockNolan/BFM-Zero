"""Frozen Q1 SMP diffusion-prior scoring for 50 Hz MuJoCo rollouts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_apply,
    quat_conjugate,
    quat_mul,
)
from smp.paths import resolve_project_file
from smp.pretrain.q1_motion import (
    FEATURE_LAYOUT,
    Q1_EE_NAMES,
    Q1_JOINT_NAMES,
    forward_motion,
    load_q1_model,
    sha256,
)
from smp.rl.utils import MotionFeatureBuffer, load_denoiser

DEFAULT_CHECKPOINT = "datasets/pretrain_ckpt/repro_lafan_run1_subject2/20260930_155112/q1_run_best.pt"
W = 10
D = 52
TIMESTEPS = (8, 15, 22)


class Q1StyleScorer:
    """Canonical 10×52 windows, with shared noise draws for fair comparisons."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, *, seed=4728, draws=2):
        if draws < 1:
            raise ValueError("At least one noise draw is required")
        self.checkpoint = resolve_project_file(checkpoint)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        profile = state["metadata"]["feature_profile"]
        if (
            profile["robot"] != "q1"
            or profile["fps"] != 50
            or profile["feature_dim"] != D
            or profile["window_size"] != W
            or profile["feature_layout"] != FEATURE_LAYOUT
            or tuple(profile["joint_names"]) != Q1_JOINT_NAMES
            or tuple(profile["ee_body_names"]) != Q1_EE_NAMES
            or profile["quaternion_order"] != "wxyz"
            or profile["rotation_encoding"] != "rotation_matrix_columns_0_and_2"
            or profile["anchor"] != "last_frame_pelvis_xy_and_yaw; root_z_in_world"
        ):
            raise ValueError("SMP checkpoint does not match the canonical Q1 feature profile")
        fk_file = resolve_project_file(profile["model_file"])
        if sha256(fk_file) != profile["model_sha256"]:
            raise ValueError("Training FK model hash mismatch")
        self.fk_model = load_q1_model(fk_file)
        self.model, self.scheduler, self.low, self.high, dim, window = load_denoiser(
            str(self.checkpoint), "cpu"
        )
        if (dim, window) != (D, W) or max(TIMESTEPS) >= self.scheduler.num_timesteps:
            raise ValueError("Unexpected denoiser width, history length, or noise schedule")
        self.noise = torch.randn((len(TIMESTEPS), draws, W, D), generator=torch.Generator().manual_seed(seed))
        self.provenance = {
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": sha256(self.checkpoint),
            "checkpoint_epoch": int(state["epoch"]),
            "fk_model": str(fk_file),
            "fk_sha256": profile["model_sha256"],
            "noise_seed": seed,
            "noise_draws_per_t": draws,
            "timesteps": list(TIMESTEPS),
            "feature_normalization": "checkpoint q01/q99 to [-1,1] with no clipping",
            "error_normalization": "none",
        }

    def _features(self, trace, episodes, frames, dt):
        qpos = torch.as_tensor(trace["qpos"], dtype=torch.float32)
        root_pos = qpos[..., :3]
        root_quat = qpos[..., 3:7]
        joint_pos = qpos[..., 7:]
        if "qvel" in trace:
            qvel = torch.as_tensor(trace["qvel"], dtype=torch.float32)
            if qvel.shape != (*qpos.shape[:2], 28):
                raise ValueError("Expected MuJoCo qvel shape [episodes, frames, 28]")
            linear = qvel[..., :3]
            angular = quat_apply(root_quat, qvel[..., 3:6])
            velocity_source = "MuJoCo qvel"
        else:
            linear = torch.gradient(root_pos, spacing=dt, dim=1)[0]
            if "root_velocity_xy" in trace:
                linear[..., :2] = torch.as_tensor(trace["root_velocity_xy"], dtype=torch.float32)
            relative = quat_mul(root_quat[:, 2:], quat_conjugate(root_quat[:, :-2]))
            angular_mid = axis_angle_from_quat(relative) / (2 * dt)
            angular = torch.cat((angular_mid[:, :1], angular_mid, angular_mid[:, -1:]), dim=1)
            velocity_source = (
                "saved root_velocity_xy and centered position/quaternion differences"
                if "root_velocity_xy" in trace else "centered position/quaternion differences"
            )
        end_effectors = forward_motion(self.fk_model, {
            "root_pos": root_pos.reshape(-1, 3),
            "root_quat": root_quat.reshape(-1, 4),
            "joint_pos": joint_pos.reshape(-1, 22),
        }).reshape(*qpos.shape[:2], len(Q1_EE_NAMES), 3)
        rows = episodes[:, None]
        buffer = MotionFeatureBuffer(len(episodes), W, 22, 5, "cpu")
        buffer.root_pos_w = root_pos[rows, frames]
        buffer.root_quat_w = root_quat[rows, frames]
        buffer.root_lin_vel_w = linear[rows, frames]
        buffer.root_ang_vel_w = angular[rows, frames]
        buffer.ee_pos_w = end_effectors[rows, frames]
        buffer.joint_pos = joint_pos[rows, frames]
        return buffer.compute_features(), velocity_source

    @torch.inference_mode()
    def score(self, trace, *, dt=0.02, start_s=2.0, end_s=None, stride=10, batch_size=256, ws=4.0, frame_mask=None):
        """Return per-episode style metrics, skipping windows containing a fall.

        All sample times use the end-of-step convention. Sample striding only
        selects windows, and each window still uses ten consecutive 50 Hz frames.
        """
        qpos = np.asarray(trace["qpos"])
        if qpos.ndim != 3 or qpos.shape[-1] != 29:
            raise ValueError("Expected trained Q1 qpos shape [episodes, frames, 29]")
        if not np.isclose(dt, 0.02) or min(stride, batch_size) < 1 or start_s < 0:
            raise ValueError("Q1 SMP expects 50 Hz states and positive window stride and batch size")
        n, horizon, _ = qpos.shape
        ordinal = np.arange(1, horizon + 1) * dt
        keep = (ordinal >= start_s - 1e-8) & (ordinal <= (end_s + 1e-8 if end_s is not None else np.inf))
        possible = np.flatnonzero(keep)
        start = np.arange(possible[0], possible[-1] - W + 2, stride) if len(possible) >= W else np.array([], dtype=int)
        if not len(start):
            raise ValueError("The evaluation interval has fewer than 10 frames")
        candidate_frames = start[:, None] + np.arange(W)
        episode_ids = np.repeat(np.arange(n), len(start))
        frames = np.tile(candidate_frames, (n, 1))
        fallen = np.asarray(trace.get("fallen", np.zeros((n, horizon), dtype=bool)), dtype=bool)
        if fallen.shape != (n, horizon):
            raise ValueError("fall mask does not match qpos")
        good = ~fallen
        if frame_mask is not None:
            frame_mask = np.asarray(frame_mask, dtype=bool)
            if frame_mask.shape != (n, horizon):
                raise ValueError("frame mask does not match qpos")
            good &= frame_mask
        valid = good[episode_ids[:, None], frames].all(axis=1)
        episode_ids, frames = episode_ids[valid], frames[valid]
        if len(episode_ids):
            feat, velocity_source = self._features(trace, episode_ids, frames, dt)
            errors = []
            for feature in feat.split(batch_size):
                x0 = 2.0 * (feature - self.low) / (self.high - self.low + 1e-8) - 1.0
                loss = torch.zeros(len(x0))
                for t, noise_bank in zip(TIMESTEPS, self.noise, strict=True):
                    timestep = torch.full((len(x0),), t, dtype=torch.long)
                    for eps in noise_bank:
                        noise = eps.expand_as(x0)
                        xt = self.scheduler.add_noise(x0, noise, timestep)
                        loss += (self.model(xt, timestep) - noise).square().mean(dim=(-1, -2))
                errors.append(loss / (len(TIMESTEPS) * self.noise.shape[1]))
            mse = torch.cat(errors).numpy()
            if not np.isfinite(mse).all():
                raise ValueError("Nonfinite Q1 SMP denoising error")
        else:
            mse = np.array([])
            velocity_source = "MuJoCo qvel" if "qvel" in trace else "trajectory differences"
        scores = np.exp(-ws * mse)
        counts = np.bincount(episode_ids, minlength=n)
        sum_mse = np.bincount(episode_ids, weights=mse, minlength=n)
        sum_score = np.bincount(episode_ids, weights=scores, minlength=n)
        return {
            "protocol": {
                **self.provenance,
                "control_dt": dt,
                "start_s": start_s,
                "end_s": end_s,
                "stride": stride,
                "ws": ws,
                "velocity_source": velocity_source,
                "windows_possible_per_episode": len(start),
            },
            "episodes": [
                {
                    "windows": int(k),
                    "mse": float(error / k) if k else None,
                    "score": float(score / k) if k else None,
                }
                for k, error, score in zip(counts, sum_mse, sum_score, strict=True)
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="NPZ with qpos and optional qvel/fallen arrays")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--start-s", type=float, default=2.0)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    with np.load(args.trace, allow_pickle=False) as loaded:
        trace = {k: loaded[k][:args.limit] for k in ("qpos", "qvel", "fallen", "root_velocity_xy") if k in loaded}
    result = Q1StyleScorer(args.checkpoint, draws=args.draws).score(
        trace, start_s=args.start_s, end_s=args.end_s, stride=args.stride, batch_size=args.batch_size
    )
    result["trace"] = str(args.trace)
    result["elapsed_s"] = time.monotonic() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Scored {sum(r['windows'] for r in result['episodes'])} Q1 SMP windows in {result['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
