import numpy as np
from experiments.q1_bfm_zero_steer.reward import SteeringLatents
from experiments.q1_bfm_zero_steer.scheduler import Schedule, angle_delta
from experiments.q1_bfm_zero_steer.study import metrics

def test_direction_wrap_and_stop():
    z = np.zeros((2, 4, 256), dtype=np.float32)
    z[0, :, 0] = 16
    z[1, :, 1] = 16
    s = Schedule("smooth", SteeringLatents([0, 2], z), acceleration=2.4, latent_tau=.12)
    c = s.controller(.02)
    c.latent(.7, 179, 0)
    out = c.latent(.7, -179, 0)
    assert abs(angle_delta(-179, c.angle)) < .01
    assert np.isclose(np.linalg.norm(out), 16)
    np.testing.assert_array_equal(c.latent(0, -179, 0), z[0, 0])
    assert s.controller(.02).speed == 0

def test_stop_cannot_match_an_active_command():
    vel = np.zeros((40, 2))
    dst = np.tile([1., 0.], (40, 1))
    mask = np.zeros(40, dtype=bool)
    stopped = metrics(vel, dst, .7, mask, False)
    working = metrics(.7 * dst, dst, .7, mask, False)
    assert stopped["stall_fraction"] == 1 and stopped["direction_mae_deg"] is None
    assert working["loss"] < stopped["loss"]
