from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.augmentation import augment_frame, augment_pose_window


class AugmentationTests(unittest.TestCase):
    def test_frame_variants_preserve_shape_and_dtype(self) -> None:
        frame = np.full((32, 48, 3), 128, dtype=np.uint8)
        for variant in (
            "grayscale",
            "low_light",
            "contrast",
            "noise",
            "motion_blur",
            "occlusion",
            "camera_shake",
            "compression",
            "downsample",
            "partial_exit",
        ):
            output = augment_frame(
                frame,
                variant,
                np.random.default_rng(42),
            )
            self.assertEqual(output.shape, frame.shape)
            self.assertEqual(output.dtype, frame.dtype)

    def test_pose_augmentation_is_reproducible(self) -> None:
        values = np.ones((32, 60), dtype=np.float32)
        first = augment_pose_window(values, np.random.default_rng(7))
        second = augment_pose_window(values, np.random.default_rng(7))
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, values.shape)

    def test_robust_pose_augmentation_is_reproducible(self) -> None:
        values = np.ones((32, 60), dtype=np.float32)
        values[:, :51] = np.tile(
            np.asarray([0.5, 0.5, 0.9], dtype=np.float32),
            17,
        )
        first = augment_pose_window(
            values,
            np.random.default_rng(17),
            profile="robust",
        )
        second = augment_pose_window(
            values,
            np.random.default_rng(17),
            profile="robust",
        )
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, values.shape)
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue(np.all((first[:, 57:60] >= 0.0)))
        self.assertTrue(np.all((first[:, 57:60] <= 1.0)))


if __name__ == "__main__":
    unittest.main()
