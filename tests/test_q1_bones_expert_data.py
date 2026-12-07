"""Exercise deterministic BONES-SEED sampling and root quaternion resampling."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bfm_zero_q1.bones_expert_data import MIN_CLIP_FRAMES, PackedClip, resampled_motion, sample_windows
from bfm_zero_q1.expert_data import NUM_Q1_JOINTS, Q1Skeleton


class BonesExpertDataTest(unittest.TestCase):
    def test_deterministic_selection_preserves_source_groups_and_minimum_length(self):
        sources = ["a/run.bvh", "a/run_M.bvh", "a/short.bvh", "b/walk.bvh", "b/obstacle_jump.bvh"]
        catalog = [
            PackedClip(source, f"sha{index}", "retarget", index * 600, index * 600 + (200 if "short" in source else 600))
            for index, source in enumerate(sources)
        ]
        settings = {
            "target_frames": 500,
            "seed": 7,
            "min_frames": MIN_CLIP_FRAMES,
            "max_frames": 300,
            "exclude_keywords": ("obstacle",),
        }
        windows = sample_windows(catalog, **settings)
        self.assertEqual(windows, sample_windows(list(reversed(catalog)), **settings))
        self.assertEqual({window.clip.group for window in windows}, {"a/run", "b/walk"})
        self.assertEqual(sum(window.frames for window in windows), settings["target_frames"])
        for window in windows:
            self.assertGreaterEqual(window.frames, MIN_CLIP_FRAMES)
            self.assertGreaterEqual(window.start, window.clip.start)
            original_end = window.start + (window.frames - 1) * 50 / 30
            self.assertLessEqual(original_end, window.clip.stop - 1)

    def test_resampling_uses_wxyz_input_and_handles_quaternion_signs(self):
        names = tuple(f"joint_{i}" for i in range(NUM_Q1_JOINTS))
        axes = np.eye(3, dtype=np.float32)[np.arange(NUM_Q1_JOINTS) % 3]
        skeleton = Q1Skeleton(("pelvis", *names), names, axes)
        packed_time = np.arange(6) / 50
        time = np.arange(4) / 30
        pos = np.stack((packed_time, 2 * packed_time, 0.65 + packed_time), axis=-1)
        xyzw = Rotation.from_rotvec(np.stack((0 * packed_time, 0 * packed_time, 2 * packed_time), axis=-1)).as_quat()
        xyzw[1::2] *= -1  # Identical physical rotations with alternating representations.
        dof = packed_time[:, None] * np.arange(NUM_Q1_JOINTS)
        result = resampled_motion(pos, xyzw[:, [3, 0, 1, 2]], dof[:, ::-1], names[::-1], skeleton, "clip", 4)
        np.testing.assert_allclose(result["root_trans_offset"], np.stack((time, 2 * time, 0.65 + time), axis=-1))
        np.testing.assert_allclose(result["pose_aa"][:, 0], np.stack((0 * time, 0 * time, 2 * time), axis=-1))
        np.testing.assert_allclose(result["pose_aa"][:, 1:], time[:, None, None] * np.arange(NUM_Q1_JOINTS)[None, :, None] * axes)
        self.assertEqual(result["motion_name"], "clip")
        self.assertEqual(result["fps"], 30)


if __name__ == "__main__":
    unittest.main()
