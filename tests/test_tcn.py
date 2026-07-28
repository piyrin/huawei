from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401

from fall_detector.schemas import PoseFeature
from fall_detector.temporal.tcn import LightweightTCN, TCNTemporalModel


class TCNTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
