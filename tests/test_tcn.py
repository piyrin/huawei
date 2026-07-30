from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import _bootstrap  # noqa: F401

from fall_detector.schemas import PoseFeature
from fall_detector.temporal.tcn import (
    LightweightTCN,
    MultiTaskTCN,
    MultiTaskTCNV3,
    TCNTemporalModel,
)
from tools.train_multitask_tcn import (
    AsymmetricBinaryFocalLoss,
    _action_class_weight_tensor,
    _selection_score as _multitask_selection_score,
)
from tools.train_tcn import (
    ClassBalancedFocalLoss,
    _checkpoint_probabilities,
    _class_weights,
    _selection_score,
)


class TCNTests(unittest.TestCase):
    def test_balanced_sampler_does_not_double_weight_action_ce(self) -> None:
        weights = np.asarray([0.5, 2.0], dtype=np.float32)
        self.assertIsNone(
            _action_class_weight_tensor(
                weights,
                source_balanced=True,
                device=torch.device("cpu"),
            )
        )
        actual = _action_class_weight_tensor(
            weights,
            source_balanced=False,
            device=torch.device("cpu"),
        )
        assert actual is not None
        torch.testing.assert_close(actual, torch.from_numpy(weights))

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

    def test_multitask_forward_loss_and_runtime_reload(self) -> None:
        model = MultiTaskTCN(
            input_features=60,
            channels=8,
            classes=6,
            dropout=0.0,
            pooling="mean_max",
        )
        batch = torch.zeros((3, 32, 60), dtype=torch.float32)
        action, event, lying = model(batch)
        self.assertEqual(tuple(action.shape), (3, 6))
        self.assertEqual(tuple(event.shape), (3,))
        self.assertEqual(tuple(lying.shape), (3,))

        focal = AsymmetricBinaryFocalLoss(
            positive_gamma=0.0,
            negative_gamma=0.0,
        )
        logits = torch.tensor([0.3, -0.7], dtype=torch.float32)
        targets = torch.tensor([1.0, 0.0], dtype=torch.float32)
        torch.testing.assert_close(
            focal(logits, targets),
            F.binary_cross_entropy_with_logits(logits, targets),
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "multitask.pt"
            torch.save(
                {
                    "checkpoint_schema": "multitask_tcn_v2",
                    "state_dict": model.state_dict(),
                    "labels": [
                        "normal",
                        "sit",
                        "bend",
                        "lie",
                        "fall",
                        "fallen",
                    ],
                    "feature_mean": [0.0] * 60,
                    "feature_std": [1.0] * 60,
                    "model_config": {
                        "architecture": "multitask_tcn_v2",
                        "input_features": 60,
                        "channels": 8,
                        "dropout": 0.0,
                        "pooling": "mean_max",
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
        self.assertIn("event_probability", prediction.details)
        self.assertIn("lying_probability", prediction.details)
        self.assertEqual(
            prediction.fall_probability,
            prediction.details["event_probability"],
        )

    def test_multitask_v3_outputs_and_runtime_details(self) -> None:
        model = MultiTaskTCNV3(
            input_features=60,
            channels=8,
            classes=6,
            dropout=0.0,
            recent_frames=4,
        )
        batch = torch.zeros((2, 32, 60), dtype=torch.float32)
        action, event, landing, bend = model(batch)
        self.assertEqual(tuple(action.shape), (2, 6))
        self.assertEqual(tuple(event.shape), (2,))
        self.assertEqual(tuple(landing.shape), (2,))
        self.assertEqual(tuple(bend.shape), (2,))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "v3.pt"
            torch.save(
                {
                    "checkpoint_schema": "multitask_tcn_v3",
                    "state_dict": model.state_dict(),
                    "labels": [
                        "normal",
                        "sit",
                        "bend",
                        "lie",
                        "fall",
                        "fallen",
                    ],
                    "feature_mean": [0.0] * 60,
                    "feature_std": [1.0] * 60,
                    "model_config": {
                        "architecture": "multitask_tcn_v3",
                        "input_features": 60,
                        "channels": 8,
                        "dropout": 0.0,
                        "recent_frames": 4,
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
                    metrics={
                        "visible_ratio": 0.6,
                        "center_y": index / 100,
                    },
                )
                for index in range(32)
            ]
            prediction = runtime.predict(sequence)
        for key in (
            "event_probability",
            "landing_probability",
            "bend_probability",
            "rule_probability",
            "pose_reliability",
        ):
            self.assertIn(key, prediction.details)

    def test_multitask_selection_requires_all_action_gates(self) -> None:
        passing = {
            "event": {"recall": 0.81, "precision": 0.60, "f1": 0.69},
            "classification": {
                "macro_f1": 0.70,
                "per_class": {
                    "bend": {"f1": 0.51},
                    "sit": {"f1": 0.81},
                    "lie": {"f1": 0.71},
                },
            },
            "domains": {
                "omnifall": {
                    "event": {
                        "f1": 0.65,
                        "true_positive": 8,
                        "false_negative": 2,
                    }
                }
            },
        }
        failing = {
            **passing,
            "classification": {
                "macro_f1": 0.72,
                "per_class": {
                    "bend": {"f1": 0.49},
                    "sit": {"f1": 0.82},
                    "lie": {"f1": 0.72},
                },
            },
        }
        passing_score = _multitask_selection_score(
            passing,
            0.5,
            minimum_recall=0.80,
            minimum_precision=0.50,
            minimum_event_f1=0.60,
            minimum_bend_f1=0.50,
            minimum_sit_f1=0.80,
            minimum_lie_f1=0.70,
        )
        failing_score = _multitask_selection_score(
            failing,
            0.4,
            minimum_recall=0.80,
            minimum_precision=0.50,
            minimum_event_f1=0.60,
            minimum_bend_f1=0.50,
            minimum_sit_f1=0.80,
            minimum_lie_f1=0.70,
        )
        self.assertGreater(passing_score, failing_score)

    def test_hard_negative_checkpoint_probabilities_are_normalized(self) -> None:
        model = LightweightTCN(
            input_features=4,
            channels=4,
            classes=2,
            dropout=0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "miner.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": ["normal", "fall"],
                    "feature_mean": [0.0] * 4,
                    "feature_std": [1.0] * 4,
                    "model_config": {
                        "input_features": 4,
                        "channels": 4,
                        "dropout": 0.0,
                        "pooling": "mean",
                    },
                },
                checkpoint,
            )
            features = np.zeros((5, 8, 4), dtype=np.float32)
            probabilities, labels = _checkpoint_probabilities(
                checkpoint,
                features,
                torch.device("cpu"),
            )
        self.assertEqual(labels, ["normal", "fall"])
        self.assertEqual(probabilities.shape, (5, 2))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones((5,), dtype=np.float32),
            atol=1e-6,
        )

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
