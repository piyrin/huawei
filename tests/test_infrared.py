from __future__ import annotations

import unittest

import cv2
import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.infrared import (
    InfraredPreprocessor,
    percentile_normalize,
    preprocess_infrared_frame,
)


class InfraredTests(unittest.TestCase):
    def test_percentile_normalization_handles_constant_frame(self) -> None:
        frame = np.full((8, 8), 17, dtype=np.uint16)
        output = percentile_normalize(frame)
        self.assertEqual(output.dtype, np.uint8)
        self.assertFalse(np.any(output))

    def test_thermal_strategies_return_three_channel_uint8(self) -> None:
        gradient = np.arange(64, dtype=np.uint16).reshape(8, 8) * 100
        for strategy in ("percentile", "clahe", "inverted_clahe"):
            output = preprocess_infrared_frame(
                gradient,
                modality="thermal",
                strategy=strategy,
            )
            self.assertEqual(output.shape, (8, 8, 3))
            self.assertEqual(output.dtype, np.uint8)

    def test_inversion_changes_polarity(self) -> None:
        gradient = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
        regular = preprocess_infrared_frame(
            gradient, modality="thermal", strategy="clahe"
        )
        inverted = preprocess_infrared_frame(
            gradient, modality="thermal", strategy="inverted_clahe"
        )
        self.assertLess(
            float(cv2.cvtColor(regular, cv2.COLOR_BGR2GRAY)[0, 0]),
            float(cv2.cvtColor(inverted, cv2.COLOR_BGR2GRAY)[0, 0]),
        )

    def test_rgb_preprocessor_is_noop(self) -> None:
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        processor = InfraredPreprocessor(modality="rgb", strategy="percentile")
        self.assertIs(processor.process(frame), frame)


if __name__ == "__main__":
    unittest.main()
