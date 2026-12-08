"""Compare velocity and yaw-rate reward composition on the same Q1 replay."""

import numpy as np

from .face_control import YAW_BANDWIDTH, YAW_RATES, pelvis_heading_and_rate
from .reward import LocomotionState, project_z, standing_score, unit_direction, velocity_in_heading


FORWARD_REWARD_CANDIDATES = ("product", "yaw_floor_50", "yaw_floor_70", "additive_70")

REWARD_FORMULAS = {
    "product": "upright * progress * velocity * yaw_rate",
    "yaw_floor_50": "upright * progress * velocity * (0.5 + 0.5 * yaw_rate)",
    "yaw_floor_70": "upright * progress * velocity * (0.7 + 0.3 * yaw_rate)",
    "additive_70": "upright * progress * (0.7 * velocity + 0.3 * yaw_rate)",
}


def _compose_reward(variant, upright_progress, speed_match, yaw_match):
    if variant == "product":
        return (upright_progress * speed_match)[None, :] * yaw_match[:, None, :]
    if variant == "additive_70":
        return upright_progress[None, :] * (0.7 * speed_match[None, :] + 0.3 * yaw_match[:, None, :])
    floor = 0.5 if variant == "yaw_floor_50" else 0.7
    return (upright_progress * speed_match)[None, :] * (floor + (1 - floor) * yaw_match[:, None, :])


def infer_forward_turn_tables(
    replay, speeds, angle_step, standing_height, inverse_temperature=10.0,
    variants=FORWARD_REWARD_CANDIDATES, *, yaw_bandwidth=YAW_BANDWIDTH, velocity_xy=None,
):
    """Return yaw-rate × speed × local-bearing latent tables and replay diagnostics.

    All variants share the stand-and-turn score at zero speed. The input
    velocity defaults to the pelvis velocity from replay. Supply an aligned
    velocity array for a controlled comparison against torso CoM velocity.
    """
    speeds = np.asarray(speeds, dtype=float)
    if (
        speeds.ndim != 1 or len(speeds) < 2 or speeds[0] != 0 or not np.isfinite(speeds).all()
        or np.any(np.diff(speeds) <= 0)
    ):
        raise ValueError("Expected increasing speed knots from zero")
    if not np.isfinite(angle_step) or not 0 < angle_step <= 180:
        raise ValueError("Expected a finite bearing step in (0, 180]")
    angle_count = round(360 / angle_step)
    if not np.isclose(angle_count * angle_step, 360):
        raise ValueError("Bearing step must divide 360 degrees")
    if not np.isfinite([standing_height, inverse_temperature, yaw_bandwidth]).all():
        raise ValueError("Height, inverse temperature and yaw bandwidth must be finite")
    if standing_height <= 0 or inverse_temperature < 0 or yaw_bandwidth <= 0:
        raise ValueError("Height and yaw bandwidth must be positive and inverse temperature nonnegative")

    variants = tuple(dict.fromkeys(variants))
    if not variants or any(name not in REWARD_FORMULAS for name in variants):
        raise ValueError(f"Expected reward candidates from {FORWARD_REWARD_CANDIDATES}")
    with np.load(replay, allow_pickle=False) as archive:
        qpos, qvel, embedding = (archive[key] for key in ("qpos", "qvel", "embedding"))
    count = len(qpos)
    if count == 0 or qpos.shape != (count, 29) or qvel.shape != (count, 28) or embedding.shape != (count, 256):
        raise ValueError("Expected aligned Q1 successor qpos, qvel and 256-D embeddings")
    velocity = qvel[:, :2] if velocity_xy is None else np.asarray(velocity_xy)
    if velocity.shape != (count, 2) or not all(np.isfinite(a).all() for a in (qpos, qvel, embedding, velocity)):
        raise ValueError("Expected finite states, embeddings and aligned XY velocities")

    yaw, yaw_rate = pelvis_heading_and_rate(qpos, qvel)
    pelvis_up = 1 - 2 * np.square(qpos[:, 4:6]).sum(axis=1)
    state = LocomotionState(velocity, yaw, qpos[:, 2], pelvis_up, qvel[:, 3:6])
    upright = standing_score(state, standing_height)
    local = velocity_in_heading(state.velocity_xy, yaw)
    bearings = np.arange(angle_count) * angle_step
    direction = unit_direction(bearings)
    along = direction @ local.T
    across = (direction[:, [1, 0]] * np.array([-1, 1])) @ local.T
    yaw_error = yaw_rate[None, :] - YAW_RATES[:, None]
    yaw_match = np.exp(-0.5 * (yaw_error / yaw_bandwidth) ** 2)
    stationary = upright * np.exp(-0.5 * np.square(local / 0.16).sum(axis=1))

    speed_magnitude = np.linalg.norm(local, axis=1)
    bearing_match = along >= np.cos(np.deg2rad(25)) * speed_magnitude
    standing_match = (pelvis_up >= 0.8) & (qpos[:, 2] >= 0.35)
    yaw_band_match = np.abs(yaw_error) <= 0.4
    banks = {name: [] for name in variants}
    diagnostics = {name: {"effective_samples": [], "max_reward": [], "on_target_weight_share": []}
                   for name in variants}
    support_counts = []

    for speed in speeds:
        if speed == 0:
            reference_reward = stationary[None, None, :] * yaw_match[:, None, :]
            velocity_band_match = (speed_magnitude <= 0.16)[None, :]
        else:
            longitudinal_error = (along - speed) / max(0.18, 0.30 * speed)
            lateral_error = across / max(0.14, 0.23 * speed)
            progress = np.clip(along / max(0.11, 0.45 * speed), 0, 1)
            upright_progress = upright * progress
            speed_match = np.exp(-0.5 * (longitudinal_error ** 2 + lateral_error ** 2))
            velocity_band_match = bearing_match & (np.abs(speed_magnitude - speed) <= max(0.2, 0.25 * speed))
        in_target = velocity_band_match[None, :, :] & (yaw_band_match & standing_match)[:, None, :]
        support_counts.append(in_target.sum(axis=2))

        for name in variants:
            if speed == 0:
                reward = reference_reward.astype(np.float32)
            else:
                reward = _compose_reward(name, upright_progress, speed_match, yaw_match).astype(np.float32)
            maximum = reward.max(axis=2, keepdims=True)
            if np.any(maximum <= 0):
                raise ValueError(f"No positive replay support for {name} at {speed:g} m/s")
            weight = reward * np.exp(inverse_temperature * (reward - maximum))
            latent = project_z(weight.reshape(-1, count) @ embedding).reshape(len(YAW_RATES), -1, 256)
            banks[name].append(np.repeat(latent, angle_count, axis=1) if speed == 0 else latent)
            total = weight.sum(axis=2, dtype=np.float64)
            square_total = np.square(weight, dtype=np.float64).sum(axis=2)
            diagnostics[name]["effective_samples"].append(np.square(total) / square_total)
            diagnostics[name]["max_reward"].append(maximum[:, :, 0])
            diagnostics[name]["on_target_weight_share"].append((weight * in_target).sum(axis=2) / total)

    # Repeat the direction-independent zero-speed diagnostics across bearings.
    def along_speed(entries):
        return np.stack([np.broadcast_to(entry, (len(YAW_RATES), angle_count)) for entry in entries], axis=1)

    support = {
        "axis_order": ["yaw_rate_rad_s", "speed_m_s", "bearing_deg"],
        "yaw_rates_rad_s": YAW_RATES.tolist(),
        "speeds_m_s": speeds.tolist(),
        "bearings_deg": bearings.tolist(),
        "replay_samples": count,
        "velocity_signal": "pelvis" if velocity_xy is None else "external_aligned_xy",
        "inverse_temperature": inverse_temperature,
        "yaw_bandwidth_rad_s": yaw_bandwidth,
        "support_thresholds": {
            "pelvis_height_m": 0.35, "pelvis_up": 0.8, "yaw_rate_error_rad_s": 0.4,
            "travel_error_deg": 25, "speed_error_floor_m_s": 0.2, "relative_speed_error": 0.25,
            "stop_speed_m_s": 0.16,
        },
        "joint_match_count": along_speed(support_counts).tolist(),
        "variants": {
            name: {"formula": REWARD_FORMULAS[name], **{key: along_speed(values).tolist()
                    for key, values in metrics.items()}}
            for name, metrics in diagnostics.items()
        },
    }
    return {name: np.stack(latents, axis=1) for name, latents in banks.items()}, support
