from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from fall_detector.dataset import (
    ManifestRecord,
    iter_window_bounds,
    label_at_time,
    map_omnifall_label,
    validate_manifest,
)


class DatasetTests(unittest.TestCase):
    def test_omnifall_labels_map_to_six_classes(self) -> None:
        expected = {
            "walk": "normal",
            "sit_down": "sit",
            "squatting": "bend",
            "lie_down": "lie",
            "fall": "fall",
            "fallen": "fallen",
        }
        for raw, canonical in expected.items():
            self.assertEqual(map_omnifall_label(raw), canonical)
        self.assertEqual(
            map_omnifall_label("other", "adl/PickupObjectS1"),
            "bend",
        )
        self.assertEqual(map_omnifall_label("other", "adl/HopS1"), "normal")

    def test_video_leakage_is_rejected(self) -> None:
        rows = [
            ManifestRecord.from_row(
                {
                    "dataset": "demo",
                    "video_path": "same.mp4",
                    "raw_label": "fall",
                    "label": "fall",
                    "split": split,
                }
            )
            for split in ("train", "test")
        ]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_manifest(rows)

    def test_subject_leakage_can_be_enforced(self) -> None:
        rows = [
            ManifestRecord.from_row(
                {
                    "dataset": "demo",
                    "video_path": f"{split}.mp4",
                    "subject_id": "person_01",
                    "raw_label": "fall",
                    "label": "fall",
                    "split": split,
                }
            )
            for split in ("train", "test")
        ]
        report = validate_manifest(rows)
        self.assertEqual(report["subject_overlap"], ["demo:person_01"])
        with self.assertRaisesRegex(ValueError, "Subject split leakage"):
            validate_manifest(rows, enforce_subject_disjoint=True)

    def test_segment_boundaries_are_start_inclusive_end_exclusive(self) -> None:
        records = [
            ManifestRecord.from_row(
                {
                    "dataset": "demo",
                    "video_path": "clip.mp4",
                    "raw_label": raw_label,
                    "label": label,
                    "start_time": start,
                    "end_time": end,
                    "split": "train",
                }
            )
            for raw_label, label, start, end in (
                ("fall", "fall", 0.0, 1.0),
                ("fallen", "fallen", 1.0, 3.0),
            )
        ]
        self.assertEqual(label_at_time(records, 0.999)[0], "fall")
        self.assertEqual(label_at_time(records, 1.0)[0], "fallen")
        self.assertEqual(label_at_time(records, 3.0)[0], "unknown")

    def test_window_bounds_make_endpoint_label_causal(self) -> None:
        labels = ["normal"] * 31 + ["fall"] + ["fallen"] * 8
        bounds = list(iter_window_bounds(len(labels), 32, 8))
        self.assertEqual(bounds, [(0, 32), (8, 40)])
        self.assertEqual([labels[stop - 1] for _, stop in bounds], ["fall", "fallen"])


if __name__ == "__main__":
    unittest.main()
