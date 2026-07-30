from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.ir_preprocess import InfraredPreprocessor


def make_rgb_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """A colourful frame with high saturation."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            frame[y, x] = (x % 256, (y * 2) % 256, ((x + y) * 3) % 256)
    return frame


def make_ir_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """A grayscale (zero-saturation) frame simulating thermal input."""
    gray = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        gray[y, :] = np.clip(y * 255 // h, 0, 255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def make_single_channel_ir(h: int = 480, w: int = 640) -> np.ndarray:
    return np.random.randint(0, 256, (h, w), dtype=np.uint8)


class InfraredPreprocessorTests(unittest.TestCase):
    # ------------------------------------------------------------------ #
    #  Modality detection
    # ------------------------------------------------------------------ #

    def test_detect_rgb_frame(self) -> None:
        frame = make_rgb_frame()
        self.assertEqual(InfraredPreprocessor.detect_modality(frame), "rgb")

    def test_detect_ir_frame(self) -> None:
        frame = make_ir_frame()
        self.assertEqual(InfraredPreprocessor.detect_modality(frame), "ir")

    def test_detect_single_channel_is_ir(self) -> None:
        frame = make_single_channel_ir()
        self.assertEqual(InfraredPreprocessor.detect_modality(frame), "ir")

    # ------------------------------------------------------------------ #
    #  Output shape / dtype
    # ------------------------------------------------------------------ #

    def test_auto_rgb_passes_through(self) -> None:
        proc = InfraredPreprocessor(modality="auto")
        frame = make_rgb_frame()
        out = proc.process(frame)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(proc.last_modality, "rgb")

    def test_auto_ir_enhances(self) -> None:
        proc = InfraredPreprocessor(modality="auto")
        frame = make_ir_frame()
        out = proc.process(frame)
        self.assertEqual(out.ndim, 3)
        self.assertEqual(out.shape[2], 3)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(proc.last_modality, "ir")

    def test_ir_mode_always_enhances(self) -> None:
        proc = InfraredPreprocessor(modality="ir")
        rgb_frame = make_rgb_frame()
        out = proc.process(rgb_frame)
        self.assertEqual(out.ndim, 3)
        self.assertEqual(out.shape[2], 3)
        self.assertEqual(proc.last_modality, "ir")
        # Pseudo-colour should differ from the original RGB.
        self.assertFalse(np.array_equal(out, rgb_frame))

    def test_rgb_mode_bypasses(self) -> None:
        proc = InfraredPreprocessor(modality="rgb")
        frame = make_rgb_frame()
        out = proc.process(frame)
        np.testing.assert_array_equal(out, frame)
        self.assertEqual(proc.last_modality, "rgb")

    def test_single_channel_input_becomes_three_channel(self) -> None:
        proc = InfraredPreprocessor(modality="ir")
        gray = make_single_channel_ir()
        out = proc.process(gray)
        self.assertEqual(out.ndim, 3)
        self.assertEqual(out.shape[2], 3)

    # ------------------------------------------------------------------ #
    #  Colormap options
    # ------------------------------------------------------------------ #

    def test_colormap_none_produces_grayscale_bgr(self) -> None:
        proc = InfraredPreprocessor(modality="ir", colormap="none")
        frame = make_ir_frame()
        out = proc.process(frame)
        # All three channels should be identical for grayscale replication.
        np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1])
        np.testing.assert_array_equal(out[:, :, 1], out[:, :, 2])

    def test_colormap_inferno_produces_colour(self) -> None:
        proc = InfraredPreprocessor(modality="ir", colormap="inferno")
        frame = make_ir_frame()
        out = proc.process(frame)
        # Pseudo-colour should have at least some channel variation.
        diff = np.abs(out[:, :, 0].astype(int) - out[:, :, 2].astype(int))
        self.assertGreater(diff.mean(), 0.0)

    def test_invalid_modality_raises(self) -> None:
        with self.assertRaises(ValueError):
            InfraredPreprocessor(modality="thermal")

    def test_invalid_colormap_raises(self) -> None:
        with self.assertRaises(ValueError):
            InfraredPreprocessor(modality="ir", colormap="rainbow")

    # ------------------------------------------------------------------ #
    #  Empty / edge frames
    # ------------------------------------------------------------------ #

    def test_empty_frame_returns_empty(self) -> None:
        proc = InfraredPreprocessor(modality="auto")
        out = proc.process(np.array([]))
        self.assertEqual(out.size, 0)


# Late import so the test file does not require cv2 at collection time
# if the IR preprocessor itself is not being tested.
import cv2  # noqa: E402

if __name__ == "__main__":
    unittest.main()
