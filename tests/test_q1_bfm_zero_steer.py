import numpy as np
import pytest

from experiments.q1_bfm_zero_steer.evaluate import Command, episode_metrics
from experiments.q1_bfm_zero_steer.reward import LocomotionState, SteeringLatents, locomotion_reward


def test_locomotion_reward_uses_pelvis_relative_travel_direction():
    state = LocomotionState(
        velocity_xy=np.array([[0.0, 0.7], [0.0, -0.7], [0.0, 1.8]]),
        yaw_rad=np.full(3, np.pi / 2),
        pelvis_height=np.full(3, 0.42),
        torso_up=np.ones(3),
        torso_gyro=np.zeros((3, 3)),
    )
    reward = locomotion_reward(state, 0.7, 0, 0.38)
    assert reward[0] == pytest.approx(1.0, abs=1e-6)
    assert reward[0] > reward[2] > reward[1]
    np.testing.assert_allclose(locomotion_reward(state, 0.7, 180, 0.38)[1], reward[0])
    assert locomotion_reward(state, 0.7, 0, 0.38, "vector")[1] == 0


def test_latent_interpolation_wraps_and_preserves_the_trained_norm():
    values = np.zeros((2, 4, 256), dtype=np.float32)
    values[0, :, 0] = 16
    values[1, np.arange(4), 1 + np.arange(4)] = 16
    table = SteeringLatents([0, 1], values)
    np.testing.assert_allclose(table.latent(1, -1), table.latent(1, 359))
    np.testing.assert_allclose(table.latent(0, 123), values[0, 0])
    midway = table.latent(0.5, -45)
    assert np.linalg.norm(midway) == pytest.approx(16)
    assert all(midway[index] > 0 for index in (0, 1, 4))
    with pytest.raises(ValueError, match="Speed"):
        table.latent(1.1, 0)


def test_zero_movement_has_speed_error_and_no_direction_measurement():
    cfg = {"warmup_s": 0.0, "control_dt": 0.02, "min_direction_speed_m_s": 0.15, "standing_height_m": 0.38}
    case = Command("single", "world", 0.7, 90)
    trace = {
        "root_velocity_xy": np.zeros((4, 2)), "torso_velocity_xy": np.zeros((4, 2)),
        "target_direction_deg": np.full(4, 90.0), "fallen": np.zeros(4, dtype=bool),
        "pelvis_yaw_rad": np.full(4, np.pi / 2), "initial_yaw_rad": np.pi / 2,
        "pelvis_height_m": np.full(4, 0.42), "torso_up": np.ones(4), "torso_gyro": np.zeros((4, 3)),
        "airborne": np.zeros(4, dtype=bool),
    }
    measured = episode_metrics(case, 1, trace, cfg)
    assert measured["speed_mae_m_s"] == pytest.approx(0.7)
    assert measured["velocity_rmse_m_s"] == pytest.approx(0.7)
    assert measured["direction_mae_deg"] is None
    assert measured["direction_coverage"] == 0
    assert case.world_bearing(np.pi / 4, np.pi) == 90
    assert Command("paper", "ego", 0.7, 90).world_bearing(np.pi / 4, 0) == 135
