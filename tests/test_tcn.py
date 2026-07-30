from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import _bootstrap  # noqa: F401

from fall_detector.schemas import PoseFeature
from fall_detector.temporal.tcn import LightweightTCN, TCNTemporalModel
from tools.train_tcn import (
    ClassBalancedFocalLoss,
    _class_weights,
    _selection_score,
)


class TCNTests(unittest.TestCase):
    def test_focal_loss_gamma_zero_matches_weighted_cross_entropy(self) -> None:
        logits = torch.tensor(
            [[2.0, 0.5], [0.2, 1.8], [0.7, 0.3]],
            dtype=torch.float32,
        )
        targets = torch.tensor([0, 1, 1], dtype=torch.long)
        weights = torch.tensor([0.75, 1.5], dtype=torch.float32)
        focal = ClassBalancedFocalLoss(gamma=0.0, weight=weights)
        torch.testing.assert_close(
            focal(logits, targets),
            F.cross_entropy(logits, targets, weight=weights),
        )

    def test_effective_class_weights_and_recall_oriented_selection(self) -> None:
        weights = _class_weights(
            np.asarray([1000, 50], dtype=np.float32),
            mode="effective",
            effective_beta=0.999,
            cap=6.0,
            fall_index=1,
            fall_scale=1.5,
        )
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertLessEqual(float(weights.max()), 6.0)

        precision_oriented = {
            "macro_f1": 0.75,
            "per_class": {
                "fall": {"precision": 0.80, "recall": 0.50, "f1": 0.62}
            },
        }
        recall_oriented = {
            "macro_f1": 0.70,
            "per_class": {
                "fall": {"precision": 0.45, "recall": 0.80, "f1": 0.58}
            },
        }
        first = _selection_score(
            precision_oriented,
            0.5,
            minimum_recall=0.90,
            minimum_precision=0.30,
            beta=2.0,
        )
        second = _selection_score(
            recall_oriented,
            0.6,
            minimum_recall=0.90,
            minimum_precision=0.30,
            beta=2.0,
        )
        self.assertGreater(second, first)

    def test_forward_shape_and_checkpoint_reload(self) -> None:
        model = LightweightTCN(
            input_features=60,
            channels=8,
            classes=2,
            dropout=0.0,
        )
        batch = torch.zeros((3, 32, 60), dtype=torch.float32)
        self.assertEqual(tuple(model(batch).shape), (3, 2))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": ["normal", "fall"],
                    "feature_mean": [0.0] * 60,
                    "feature_std": [1.0] * 60,
                    "model_config": {
                        "input_features": 60,
                        "channels": 8,
                        "dropout": 0.0,
                    },
                },
                checkpoint,
            )
            runtime = TCNTemporalModel(checkpoint)
            sequence = [
                PoseFeature(
                    track_id=1,
                    vector=np.zeros((60,), dtype=np.float32),
                    timestamp=index / 12,
                    metrics={},
                )
                for index in range(32)
            ]
            prediction = runtime.predict(sequence)
            self.assertIn(prediction.label, {"normal", "fall"})

    def test_temporal_pooling_and_runtime_warmup(self) -> None:
        mean_max_model = LightweightTCN(
            input_features=60,
            channels=8,
            classes=2,
            dropout=0.0,
            pooling="mean_max",
        )
        batch = torch.zeros((2, 32, 60), dtype=torch.float32)
        self.assertEqual(tuple(mean_max_model(batch).shape), (2, 2))

        model = LightweightTCN(
            input_features=60,
            channels=8,
            classes=2,
            dropout=0.0,
            pooling="last",
        )
        self.assertEqual(tuple(model(batch).shape), (2, 2))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": ["normal", "fall"],
                    "feature_mean": [0.0] * 60,
                    "feature_std": [1.0] * 60,
                    "model_config": {
                        "input_features": 60,
                        "channels": 8,
                        "dropout": 0.0,
                        "pooling": "last",
                    },
                },
                checkpoint,
            )
            runtime = TCNTemporalModel(checkpoint, minimum_frames=8)
            short_sequence = [
                PoseFeature(
                    track_id=1,
                    vector=np.zeros((60,), dtype=np.float32),
                    timestamp=index / 12,
                    metrics={},
                )
                for index in range(7)
            ]
            prediction = runtime.predict(short_sequence)
            self.assertEqual(prediction.label, "warming_up")
            self.assertEqual(prediction.fall_probability, 0.0)


if __name__ == "__main__":
    unittest.main()
