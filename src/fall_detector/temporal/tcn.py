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


class MultiTaskTCN(nn.Module):
    """Shared lightweight encoder with action, fall-event and lying heads."""

    def __init__(
        self,
        input_features: int = 60,
        channels: int = 64,
        classes: int = 6,
        dropout: float = 0.2,
        pooling: str = "mean_max",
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
        head_features = channels * 2 if pooling == "mean_max" else channels
        self.action_head = nn.Linear(head_features, classes)
        self.event_head = nn.Linear(head_features, 1)
        self.lying_head = nn.Linear(head_features, 1)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs.transpose(1, 2)
        outputs = self.input_projection(outputs)
        outputs = self.blocks(outputs)
        if self.pooling == "last":
            return outputs[:, :, -1]
        if self.pooling == "mean_max":
            return torch.cat(
                [outputs.mean(dim=-1), outputs.amax(dim=-1)],
                dim=1,
            )
        return outputs.mean(dim=-1)

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.encode(inputs)
        return (
            self.action_head(encoded),
            self.event_head(encoded).squeeze(1),
            self.lying_head(encoded).squeeze(1),
        )


class MultiTaskTCNV3(nn.Module):
    """Transition-aware TCN with event, landing and bend auxiliaries."""

    def __init__(
        self,
        input_features: int = 60,
        channels: int = 64,
        classes: int = 6,
        dropout: float = 0.2,
        recent_frames: int = 8,
    ) -> None:
        super().__init__()
        if recent_frames < 1:
            raise ValueError("recent_frames must be positive")
        self.recent_frames = int(recent_frames)
        self.input_projection = nn.Conv1d(input_features, channels, 1)
        self.blocks = nn.Sequential(
            TemporalBlock(channels, dilation=1, dropout=dropout),
            TemporalBlock(channels, dilation=2, dropout=dropout),
            TemporalBlock(channels, dilation=4, dropout=dropout),
        )
        head_features = channels * 3
        self.action_head = nn.Linear(head_features, classes)
        self.event_head = nn.Linear(head_features, 1)
        self.landing_head = nn.Linear(head_features, 1)
        self.bend_head = nn.Linear(head_features, 1)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs.transpose(1, 2)
        outputs = self.input_projection(outputs)
        outputs = self.blocks(outputs)
        recent = outputs[:, :, -min(self.recent_frames, outputs.shape[-1]) :]
        return torch.cat(
            [
                outputs[:, :, -1],
                recent.mean(dim=-1),
                outputs.amax(dim=-1),
            ],
            dim=1,
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.encode(inputs)
        return (
            self.action_head(encoded),
            self.event_head(encoded).squeeze(1),
            self.landing_head(encoded).squeeze(1),
            self.bend_head(encoded).squeeze(1),
        )


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _sequence_evidence(
    sequence: Sequence[PoseFeature],
) -> dict[str, float]:
    visible = np.asarray(
        [item.metrics.get("visible_ratio", 0.0) for item in sequence],
        dtype=np.float32,
    )
    vertical = np.asarray(
        [item.metrics.get("vertical_velocity", 0.0) for item in sequence],
        dtype=np.float32,
    )
    rotation = np.asarray(
        [abs(item.metrics.get("torso_velocity", 0.0)) for item in sequence],
        dtype=np.float32,
    )
    centers = np.asarray(
        [item.metrics.get("center_y", 0.0) for item in sequence],
        dtype=np.float32,
    )
    lying = np.asarray(
        [item.metrics.get("is_lying", 0.0) for item in sequence],
        dtype=np.float32,
    )
    low = np.asarray(
        [item.metrics.get("low_position", 0.0) for item in sequence],
        dtype=np.float32,
    )
    drop = _ramp(float(vertical.max(initial=0.0)), 0.08, 0.45)
    torso_rotation = _ramp(float(rotation.max(initial=0.0)), 20.0, 140.0)
    center_change = _ramp(
        float(centers.max(initial=0.0) - centers.min(initial=0.0)),
        0.06,
        0.35,
    )
    recent = min(6, len(sequence))
    lying_ratio = float(lying[-recent:].mean()) if recent else 0.0
    low_ratio = float(low[-recent:].mean()) if recent else 0.0
    rule_probability = float(
        np.clip(
            0.42 * drop
            + 0.23 * torso_rotation
            + 0.20 * center_change
            + 0.10 * lying_ratio
            + 0.05 * low_ratio,
            0.0,
            1.0,
        )
    )
    return {
        "rule_probability": rule_probability,
        "dynamic_probability": float(
            np.clip(
                0.50 * drop + 0.30 * torso_rotation + 0.20 * center_change,
                0.0,
                1.0,
            )
        ),
        "pose_reliability": float(visible.mean()) if len(visible) else 0.0,
        "low_position_change": center_change,
    }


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
        architecture = str(
            settings.get(
                "architecture",
                payload.get("checkpoint_schema", "single_task"),
            )
        )
        self.multitask = architecture in {
            "multitask_tcn",
            "multitask_tcn_v2",
            "multitask_tcn_v3",
        }
        self.multitask_v3 = architecture == "multitask_tcn_v3"
        if self.multitask_v3:
            self.model = MultiTaskTCNV3(
                input_features=int(settings.get("input_features", 60)),
                channels=int(settings.get("channels", 64)),
                classes=len(labels),
                dropout=float(settings.get("dropout", 0.2)),
                recent_frames=int(settings.get("recent_frames", 8)),
            )
        else:
            model_type = MultiTaskTCN if self.multitask else LightweightTCN
            self.model = model_type(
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
            outputs = self.model(tensor)
            if self.multitask_v3:
                (
                    action_logits,
                    event_logit,
                    landing_logit,
                    bend_logit,
                ) = outputs
                probabilities = torch.softmax(action_logits, dim=-1)[0]
                event_probability = float(
                    torch.sigmoid(event_logit)[0].item()
                )
                landing_probability = float(
                    torch.sigmoid(landing_logit)[0].item()
                )
                bend_probability = float(
                    torch.sigmoid(bend_logit)[0].item()
                )
                lying_probability = landing_probability
            elif self.multitask:
                action_logits, event_logit, lying_logit = outputs
                probabilities = torch.softmax(action_logits, dim=-1)[0]
                event_probability = float(
                    torch.sigmoid(event_logit)[0].item()
                )
                lying_probability = float(
                    torch.sigmoid(lying_logit)[0].item()
                )
                landing_probability = lying_probability
                bend_probability = (
                    float(probabilities[self.labels.index("bend")].item())
                    if "bend" in self.labels
                    else 0.0
                )
            else:
                probabilities = torch.softmax(outputs, dim=-1)[0]
                event_probability = float(
                    probabilities[self.fall_index].item()
                )
                lying_probability = float(
                    probabilities[
                        self.labels.index("lie")
                    ].item()
                    + (
                        probabilities[
                            self.labels.index("fallen")
                        ].item()
                        if "fallen" in self.labels
                        else 0.0
                    )
                ) if "lie" in self.labels else 0.0
                landing_probability = lying_probability
                bend_probability = (
                    float(probabilities[self.labels.index("bend")].item())
                    if "bend" in self.labels
                    else 0.0
                )
        best_index = int(torch.argmax(probabilities).item())
        details = {
            label: float(probabilities[index].item())
            for index, label in enumerate(self.labels)
        }
        details["event_probability"] = event_probability
        details["lying_probability"] = min(1.0, lying_probability)
        details["landing_probability"] = min(1.0, landing_probability)
        details["bend_probability"] = min(1.0, bend_probability)
        details.update(_sequence_evidence(sequence))
        return TemporalPrediction(
            label=self.labels[best_index],
            fall_probability=event_probability,
            details=details,
        )
