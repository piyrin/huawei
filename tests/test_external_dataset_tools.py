from __future__ import annotations

import tempfile
import unittest
from inspect import signature
from pathlib import Path

import _bootstrap  # noqa: F401

from tools.prepare_gmdcsa24 import parse_class_segments
from tools.prepare_unn6 import infer_unn6_label, infer_unn6_modality
from tools.prepare_urfd import _contiguous_segments
from tools.extract_pose import _extract_variant, _variants_for_video


class ExternalDatasetToolTests(unittest.TestCase):
    def test_gmdcsa_class_intervals_tolerate_direction_suffix(self) -> None:
        segments = parse_class_segments(
            "Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]"
        )
        self.assertEqual(
            segments,
            [
                ("Falling (SW)", 3.4, 6.0),
                ("Sitting", 0.0, 3.4),
            ],
        )
        with self.assertRaisesRegex(ValueError, "No labelled interval"):
            parse_class_segments("Walking without timestamps")

    def test_urfd_postures_become_contiguous_action_segments(self) -> None:
        values = [(-1, 1), (-1, 2), (0, 3), (1, 4), (1, 5)]
        rows = [(frame, posture) for posture, frame in values]
        self.assertEqual(
            _contiguous_segments(
                rows,
                fps=30.0,
                is_fall_sequence=True,
            ),
            [
                ("normal", 1, 3),
                ("fall", 3, 4),
                ("fallen", 4, 6),
            ],
        )

    def test_unn6_requires_explicit_modality_and_action(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "InfraRed Set"
                / "v_OccludedFall_IR_c1.avi"
            )
            self.assertEqual(infer_unn6_modality(path), "nir")
            self.assertEqual(
                infer_unn6_label(path),
                ("occludedfall", "fall"),
            )
            with self.assertRaisesRegex(ValueError, "modality"):
                infer_unn6_modality(Path(directory) / "Fall" / "01.avi")

    def test_pose_extraction_routes_modality_to_frame_preprocessing(self) -> None:
        variant_parameters = signature(_variants_for_video).parameters
        extract_parameters = signature(_extract_variant).parameters
        self.assertNotIn("modality", variant_parameters)
        self.assertNotIn("infrared_config", variant_parameters)
        self.assertIn("modality", extract_parameters)
        self.assertIn("infrared_config", extract_parameters)


if __name__ == "__main__":
    unittest.main()
