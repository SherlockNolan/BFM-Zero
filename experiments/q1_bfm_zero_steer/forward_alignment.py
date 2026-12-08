"""Reduce forward speed temporarily while acquiring a new facing direction."""

from .scheduler import angle_delta


ALIGNMENT_GOVERNORS = {
    "head_first_mild": {"begin_deg": 40.0, "full_deg": 95.0, "min_fraction": 0.72},
    "head_first_strong": {"begin_deg": 30.0, "full_deg": 85.0, "min_fraction": 0.50},
    "head_first_pivot": {"begin_deg": 20.0, "full_deg": 75.0, "min_fraction": 0.0},
}


def govern_aligned_speed(
    speed,
    target_dir,
    face_dir,
    pelvis_yaw,
    *,
    begin_deg,
    full_deg,
    min_fraction,
    min_speed=0.60,
    alignment_tolerance_deg=10.0,
):
    """Limit only the speed request; compare rollout metrics to the raw command."""
    if speed < min_speed or abs(angle_delta(face_dir, target_dir)) > alignment_tolerance_deg:
        return speed
    error = abs(angle_delta(face_dir, pelvis_yaw))
    proportion = min(1.0, max(0.0, (error - begin_deg) / (full_deg - begin_deg)))
    smooth = proportion * proportion * (3.0 - 2.0 * proportion)
    return speed * (1.0 - (1.0 - min_fraction) * smooth)
