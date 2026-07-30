from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fall_detector.schemas import PoseFeature, TemporalPrediction
from fall_detector.temporal.base import TemporalModel


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm1d(channels)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        outputs = self.depthwise(inputs)
        outputs = self.pointwise(outputs)
        outputs = self.norm(outputs)
        outputs = self.activation(outputs)
        outputs = self.dropout(outputs)
        return outputs + residual


class LightweightTCN(nn.Module):
    def __init__(
        self,
        input_features: int = 60,
        channels: int = 64,
        classes: int = 6,
        dropout: float = 0.2,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "last", "mean_max"}:
            raise ValueError(f"Unsupported temporal pooling: {pooling}")
        self.pooling = pooling
        self.input_projection = nn.Conv1d(input_features, channels, 1)
        self.blocks = nn.Sequential(
            TemporalBlock(channels, dilation=1, dropout=dropout),
            TemporalBlock(channels, dilation=2, dropout=dropout),
            TemporalBlock(channels, dilation=4, dropout=dropout),
        )
        classifier_features = channels * 2 if pooling == "mean_max" else channels
        self.classifier = nn.Linear(classifier_features, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Expected input: batch, time, features.
        outputs = inputs.transpose(1, 2)
        outputs = self.input_projection(outputs)
        outputs = self.blocks(outputs)
        if self.pooling == "last":
            outputs = outputs[:, :, -1]
        elif self.pooling == "mean_max":
            outputs = torch.cat(
                [outputs.mean(dim=-1), outputs.amax(dim=-1)],
                dim=1,
            )
        else:
            outputs = outputs.mean(dim=-1)
        return self.classifier(outputs)


class TCNTemporalModel(TemporalModel):
    def __init__(
        self,
        checkpoint: str | Path,
        labels: list[str] | None = None,
        fall_label: str = "fall",
        device: str = "cpu",
        minimum_frames: int = 8,
    ) -> None:
        if minimum_frames < 2:
            raise ValueError("minimum_frames must be at least 2")
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        labels = labels or list(payload.get("labels", []))
        if not labels:
            raise ValueError("TCN labels are missing from arguments and checkpoint")
        if fall_label not in labels:
            raise ValueError("fall_label must be included in labels")
        settings = payload.get("model_config", {})
        self.model = LightweightTCN(
            input_features=int(settings.get("input_features", 60)),
            channels=int(settings.get("channels", 64)),
            classes=len(labels),
            dropout=float(settings.get("dropout", 0.2)),
            pooling=str(settings.get("pooling", "mean")),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(device).eval()
        self.labels = labels
        self.fall_index = labels.index(fall_label)
        self.device = device
        self.minimum_frames = int(minimum_frames)
        self.feature_mean = np.asarray(
            payload.get("feature_mean", 0.0), dtype=np.float32
        )
        self.feature_std = np.asarray(
            payload.get("feature_std", 1.0), dtype=np.float32
        )

    def predict(
        self,
        sequence: Sequence[PoseFeature],
    ) -> TemporalPrediction:
        if len(sequence) < self.minimum_frames:
            return TemporalPrediction(
                label="warming_up",
                fall_probability=0.0,
                details={"frames": float(len(sequence))},
            )
        values = np.stack([item.vector for item in sequence]).astype(np.float32)
        values = (values - self.feature_mean) / np.maximum(
            self.feature_std, 1e-6
        )
        tensor = torch.from_numpy(values).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=-1)[0]
        best_index = int(torch.argmax(probabilities).item())
        return TemporalPrediction(
            label=self.labels[best_index],
            fall_probability=float(probabilities[self.fall_index].item()),
            details={
                label: float(probabilities[index].item())
                for index, label in enumerate(self.labels)
            },
        )
