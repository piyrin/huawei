from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.metrics import (
    binary_metrics,
    classification_report,
    event_metrics,
    event_metrics_from_intervals,
)
from tools.accept_tcn_candidate import build_acceptance_report


class MetricsTests(unittest.TestCase):
    def test_candidate_acceptance_requires_every_gate(self) -> None:
        def payload(
            recall: float,
            f1: float,
            false_alarms: float,
            occlusion_f1: float,
        ) -> dict[str, object]:
            return {
                "classification": {
                    "per_class": {
                        "fall": {
                            "precision": 0.5,
                            "recall": recall,
                            "f1": f1,
                        }
                    }
                },
                "events": {
                    "tcn_state_machine": {
                        "precision": 0.5,
                        "recall": recall,
                        "f1": f1,
                        "false_alarms_per_hour": false_alarms,
                    }
                },
                "event_stratified": {
                    "variant": {
                        "occlusion": {
                            "tcn_state_machine": {"f1": occlusion_f1}
                        }
                    },
                    "dataset": {
                        "kaggle:payutch/fall-video-dataset": {
                            "tcn_state_machine": {
                                "recall": recall,
                                "f1": f1,
                            }
                        }
                    },
                },
            }

        report = build_acceptance_report(
            payload(0.81, 0.50, 100.0, 0.45),
            payload(0.86, 0.45, 120.0, 0.44),
            baseline_checkpoint="baseline.pt",
            candidate_checkpoint="candidate.pt",
            minimum_event_recall=0.804,
            minimum_event_f1=0.489,
            maximum_false_alarm_ratio=1.10,
            maximum_occlusion_f1_regression=0.02,
        )
        self.assertFalse(report["accepted"])
        self.assertEqual(
            report["selected_checkpoint"],
            "baseline.pt",
        )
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

    def test_interval_protocol_uses_full_source_duration(self) -> None:
        report = event_metrics_from_intervals(
            ["a", "a", "b"],
            np.asarray([2.0, 3.0, 2.0]),
            np.asarray([False, True, True]),
            event_sources=np.asarray(["a"]),
            event_start_times=np.asarray([1.0]),
            event_end_times=np.asarray([2.5]),
            event_observable=np.asarray([True]),
            source_ids=np.asarray(["a", "b"]),
            source_durations=np.asarray([1800.0, 1800.0]),
            max_gap=1.1,
        )
        self.assertEqual(report["true_positive"], 1)
        self.assertEqual(report["false_positive"], 1)
        self.assertAlmostEqual(report["evaluated_hours"], 1.0)
        self.assertAlmostEqual(report["false_alarms_per_hour"], 1.0)


if __name__ == "__main__":
    unittest.main()
