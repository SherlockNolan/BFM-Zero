"""State-based reward ablations for frozen Q1 BFM-Zero steering.

The replay contains independent successor states. The gait proxy scores
kinematic features that are available in each sample.
"""

import numpy as np

from experiments.g1_bfm_zero_getup.evaluate import project_z
from experiments.q1_bfm_zero_steer.reward import (
    SteeringLatents,
    locomotion_reward,
    standing_score,
    unit_direction,
    velocity_in_heading,
)

CANDIDATES = (
    "tutorial",
    "vector",
    "tutorial_progress",
    "progress_broad",
    "progress_tight",
    "speed_heading",
    "progress_gait",
)
PARAMETERS = {
    "tutorial": {"formula": "Original Q1 tutorial reward and softmax weighting"},
    "vector": {"formula": "Original SMP-style planar velocity reward"},
    "tutorial_progress": {"formula": "Tutorial score times the forward-progress gate"},
    "progress_broad": {"longitudinal_m_s": (0.28, 0.32), "cross_track_m_s": (0.20, 0.26)},
    "progress_tight": {"longitudinal_m_s": (0.16, 0.21), "cross_track_m_s": (0.12, 0.17)},
    "speed_heading": {"speed_m_s": (0.19, 0.24), "cosine_power": 4},
    "progress_gait": {
        "base": "progress_broad",
        "weight": 0.35,
        "hip_product_scale_rad2_s2": 4.0,
        "roll_pitch_gyro_scale_rad_s": 2.5,
        "pelvis_height_center_m": 0.41,
        "pelvis_height_scale_m": 0.10,
    },
}


def score(state, speed, angle_deg, standing_height, variant, *, qvel=None):
    """Score samples for a pelvis-relative velocity command.

    For positive speeds the new objectives use a progress gate
    clip(v_parallel / max(0.11 m/s, 0.45 * target_speed), 0, 1).
    Kernels use exp(-0.5 * squared_normalized_error). Each bandwidth in
    PARAMETERS is a pair (minimum in m/s, multiplier on target speed).
    """
    if variant not in PARAMETERS:
        raise ValueError(f"Unknown steering reward {variant!r}")
    if variant in ("tutorial", "vector") or speed <= 0.01:
        fallback = "vector" if variant == "vector" else "tutorial"
        return locomotion_reward(state, speed, angle_deg, standing_height, fallback)

    local = velocity_in_heading(state.velocity_xy, state.yaw_rad)
    direction = unit_direction(angle_deg)
    along = np.sum(local * direction, axis=-1)
    across = -local[..., 0] * direction[..., 1] + local[..., 1] * direction[..., 0]
    progress = np.clip(along / max(0.11, 0.45 * speed), 0, 1)
    if variant == "tutorial_progress":
        return locomotion_reward(state, speed, angle_deg, standing_height) * progress

    upright = standing_score(state, standing_height)
    if variant == "speed_heading":
        actual = np.linalg.norm(local, axis=-1)
        cosine = np.clip(along / np.maximum(actual, 1e-6), 0, 1)
        params = PARAMETERS[variant]
        minimum, relative = params["speed_m_s"]
        speed_error = (actual - speed) / max(minimum, relative * speed)
        return upright * progress * np.exp(-0.5 * speed_error**2) * cosine**params["cosine_power"]

    widths = PARAMETERS["progress_tight" if variant == "progress_tight" else "progress_broad"]
    long_minimum, long_relative = widths["longitudinal_m_s"]
    cross_minimum, cross_relative = widths["cross_track_m_s"]
    long_error = (along - speed) / max(long_minimum, long_relative * speed)
    cross_error = across / max(cross_minimum, cross_relative * speed)
    result = upright * progress * np.exp(-0.5 * (long_error**2 + cross_error**2))

    if variant == "progress_gait":
        if qvel is None or qvel.shape != (*along.shape, 28):
            raise ValueError("progress_gait requires aligned Q1 free-root qvel in the trained joint order")
        # Free root occupies 6 columns. Left/right hip pitch are Q1 joints 0/6.
        hips = qvel[..., 6] * qvel[..., 12]
        params = PARAMETERS[variant]
        opposition = 0.5 * (1 + np.tanh(-hips / params["hip_product_scale_rad2_s2"]))
        sagittal = direction[..., 0] ** 2
        opposition = (1 - sagittal) + sagittal * opposition
        gyro = np.linalg.norm(state.torso_gyro[..., :2], axis=-1) / params["roll_pitch_gyro_scale_rad_s"]
        height = (state.pelvis_height - params["pelvis_height_center_m"]) / params["pelvis_height_scale_m"]
        style = opposition * np.exp(-0.5 * (gyro**2 + height**2))
        weight = params["weight"]
        return result * (1 - weight + weight * style)

    return result


def infer_latents(
    state, embedding, speeds, angle_step, standing_height, variant, *, temperature=10.0, qvel=None,
):
    """Build the standard periodic latent grid using the selected state reward."""
    if variant in ("tutorial", "vector"):
        return SteeringLatents.infer(state, embedding, speeds, angle_step, standing_height, temperature, variant)
    if not np.isfinite(angle_step) or not 0 < angle_step <= 180:
        raise ValueError("Angle step must be in (0, 180] degrees")
    count = round(360 / angle_step)
    if not np.isclose(count * angle_step, 360):
        raise ValueError("The prompt angle step must divide 360 degrees")
    if qvel is not None:
        qvel = np.asarray(qvel)
        if not np.isfinite(qvel).all():
            raise ValueError("Replay qvel must be finite")

    headings = np.arange(count) * angle_step
    latents = []
    for speed in speeds:
        angles = headings if speed > 0.01 else [0.0]
        rewards = np.stack([
            score(
                state, speed, angle, standing_height, variant, qvel=qvel
            ) for angle in angles
        ])
        maxima = rewards.max(axis=1, keepdims=True)
        if not np.isfinite(maxima).all() or np.any(maxima <= 0):
            raise ValueError(f"Replay provides no positive support for {variant} at {speed:g} m/s")
        # Dividing r by its max leaves the projected z unchanged. Keeping r in
        # the exponential preserves the tutorial temperature exactly.
        weights = ((rewards / maxima) * np.exp(temperature * (rewards - maxima))).astype(np.float32)
        selected = project_z(weights @ embedding)
        latents.append(selected if speed > 0.01 else np.repeat(selected, count, axis=0))
    return SteeringLatents(speeds, np.stack(latents))
