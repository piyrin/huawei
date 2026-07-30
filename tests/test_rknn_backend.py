from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.pose.rknn_backend import (
    LetterboxTransform,
    RknnPoseBackend,
    decode_rknn_pose_outputs,
    letterbox_rgb,
)


def fixed_outputs(image_size: int = 640) -> list[np.ndarray]:
    heads = [
        np.zeros((1, 65, size, size), dtype=np.float32)
        for size in (80, 40, 20)
    ]
    for head in heads:
        head[:, 64] = -10.0
    anchor_index = 10 * 80 + 10
    heads[0][0, 64, 10, 10] = 10.0
    keypoints = np.zeros((1, 51, 80 * 80 + 40 * 40 + 20 * 20), dtype=np.float32)
    points = np.tile(np.asarray([100.0, 120.0, 0.9], dtype=np.float32), 17)
    keypoints[0, :, anchor_index] = points
    return [*heads, keypoints]


class FakeRuntime:
    def __init__(self, outputs: list[np.ndarray]) -> None:
        self.outputs = outputs
        self.input_shape = None
        self.released = False

    def load_rknn(self, path: str) -> int:
        return 0

    def init_runtime(self) -> int:
        return 0

    def inference(self, inputs):
        self.input_shape = inputs[0].shape
        return self.outputs

    def release(self) -> None:
        self.released = True


class RknnBackendTests(unittest.TestCase):
    def test_letterbox_round_trip_metadata(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image, transform = letterbox_rgb(frame, 640)
        self.assertEqual(image.shape, (640, 640, 3))
        self.assertAlmostEqual(transform.scale, 1 / 3)
        self.assertEqual(transform.offset_y, 140)

    def test_fixed_four_output_layout_decodes_pose(self) -> None:
        transform = LetterboxTransform(
            scale=1.0,
            offset_x=0,
            offset_y=0,
            input_width=640,
            input_height=640,
            original_width=640,
            original_height=640,
        )
        detections = decode_rknn_pose_outputs(
            fixed_outputs(),
            transform,
            confidence=0.9,
        )
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].keypoints.shape, (17, 3))
        self.assertGreater(detections[0].score, 0.99)
        self.assertAlmostEqual(float(detections[0].keypoints[0, 0]), 100.0)

    def test_backend_uses_runtime_and_releases_it(self) -> None:
        runtime = FakeRuntime(fixed_outputs())
        backend = RknnPoseBackend(
            Path(tempfile.gettempdir()) / "fake.rknn",
            runtime=runtime,
            confidence=0.9,
        )
        detections = backend.infer(np.zeros((640, 640, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 1)
        self.assertEqual(runtime.input_shape, (640, 640, 3))
        self.assertIn("npu_inference", backend.last_timings_ms)
        backend.close()
        backend.close()
        self.assertTrue(runtime.released)

    def test_unknown_output_layout_is_rejected(self) -> None:
        transform = LetterboxTransform(1.0, 0, 0, 640, 640, 640, 640)
        with self.assertRaisesRegex(ValueError, "three detection heads"):
            decode_rknn_pose_outputs([np.zeros((1, 56, 8400))], transform)


if __name__ == "__main__":
    unittest.main()
