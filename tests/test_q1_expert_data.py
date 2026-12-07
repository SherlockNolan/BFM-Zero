"""Check the official training window boundaries and Q1 pose encoding."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bfm_zero_q1.expert_data import CLIP_FRAMES, NUM_Q1_JOINTS, Q1Skeleton, reference_windows, to_expert_motion


class ExpertDataTest(unittest.TestCase):
    def test_reference_windows_use_exact_disjoint_slices(self):
        full = {
            "motion": {
                "fps": 30,
                "root_trans_offset": np.arange(3 * (2 * CLIP_FRAMES + 1)).reshape(-1, 3),
                "pose_aa": np.zeros((2 * CLIP_FRAMES + 1, 2, 3)),
            },
        }
        clipped = {
            f"motion_clip{i}": {
                key: value[i * CLIP_FRAMES : (i + 1) * CLIP_FRAMES] if isinstance(value, np.ndarray) else value
                for key, value in full["motion"].items()
            } | {"motion_name": "motion"}
            for i in range(2)
        }
        self.assertEqual(reference_windows(full, clipped)["motion_clip1"], ("motion", CLIP_FRAMES, 2 * CLIP_FRAMES))
        clipped["motion_clip1"]["root_trans_offset"] = full["motion"]["root_trans_offset"][1 : CLIP_FRAMES + 1]
        with self.assertRaisesRegex(ValueError, "does not match frames"):
            reference_windows(full, clipped)

    def test_q1_pose_reorders_joints_and_keeps_root_rotation(self):
        names = tuple(f"joint_{i}" for i in range(NUM_Q1_JOINTS))
        axes = np.eye(3, dtype=np.float32)[np.arange(NUM_Q1_JOINTS) % 3]
        skeleton = Q1Skeleton(("pelvis", *names), names, axes)
        angles = np.arange(NUM_Q1_JOINTS, dtype=np.float32)[None] * 0.05
        root_rotation = Rotation.from_rotvec([[0.0, 0.0, 0.5]]).as_quat()
        source = {
            "fps": 30,
            "quaternion_order": "xyzw",
            "joint_names": names[::-1],
            "root_pos": np.array([[0.1, 0.2, 0.4]]),
            "root_rot": root_rotation,
            "dof_pos": angles[:, ::-1],
        }
        converted = to_expert_motion(source, skeleton, "example", 1)
        np.testing.assert_array_equal(converted["dof"], angles)
        np.testing.assert_array_equal(converted["pose_aa"][:, 1:], angles[..., None] * axes)
        np.testing.assert_allclose(converted["pose_aa"][:, 0], [[0.0, 0.0, 0.5]], atol=1e-7)
        self.assertEqual(converted["pose_aa"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
