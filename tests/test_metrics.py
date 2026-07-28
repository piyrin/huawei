from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.metrics import (
    binary_metrics,
    classification_report,
    event_metrics,
)


class MetricsTests(unittest.TestCase):
    def test_classification_metrics(self) -> None:
        targets = np.asarray([0, 0, 1, 1])
        predictions = np.asarray([0, 1, 1, 1])
        report = classification_report(
            targets,
            predictions,
            ["normal", "fall"],
        )
        self.assertAlmostEqual(report["accuracy"], 0.75)
        self.assertEqual(report["confusion_matrix"], [[1, 1], [0, 2]])
        fall = binary_metrics(targets == 1, predictions == 1)
        self.assertAlmostEqual(fall["recall"], 1.0)

    def test_event_matching_and_delay(self) -> None:
        sources = ["a"] * 6
        timestamps = np.asarray([0, 1, 2, 3, 4, 5], dtype=float)
        truth = np.asarray([0, 1, 1, 0, 0, 0], dtype=bool)
        predicted = np.asarray([0, 0, 1, 1, 0, 0], dtype=bool)
        report = event_metrics(
            sources,
            timestamps,
            truth,
            predicted,
            max_gap=1.1,
        )
        self.assertEqual(report["true_positive"], 1)
        self.assertEqual(report["false_positive"], 0)
        self.assertAlmostEqual(report["mean_alarm_delay_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
