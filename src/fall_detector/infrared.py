from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from fall_detector.dataset import normalize_modality


INFRARED_STRATEGIES = ("none", "percentile", "clahe", "inverted_clahe")


def _as_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def percentile_normalize(
    gray: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    values = np.asarray(gray)
    low, high = np.percentile(values, [lower_percentile, upper_percentile])
    if float(high - low) < 1e-6:
        return np.zeros(values.shape, dtype=np.uint8)
    normalized = (values.astype(np.float32) - float(low)) * (
        255.0 / float(high - low)
    )
    return np.clip(normalized, 0.0, 255.0).astype(np.uint8)


def preprocess_infrared_frame(
    frame: np.ndarray,
    *,
    modality: str,
    strategy: str = "percentile",
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: int = 8,
) -> np.ndarray:
    canonical_modality = normalize_modality(modality)
    normalized_strategy = strategy.strip().lower()
    if normalized_strategy not in INFRARED_STRATEGIES:
        raise ValueError(
            f"Unsupported infrared strategy: {strategy!r}; "
            f"expected one of {INFRARED_STRATEGIES}"
        )
    if canonical_modality == "rgb" or normalized_strategy == "none":
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return frame

    gray = percentile_normalize(_as_gray(frame))
    if normalized_strategy in {"clahe", "inverted_clahe"}:
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=(int(clahe_grid_size), int(clahe_grid_size)),
        )
        gray = clahe.apply(gray)
    if normalized_strategy == "inverted_clahe":
        gray = 255 - gray
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@dataclass(slots=True)
class InfraredPreprocessor:
    modality: str = "rgb"
    strategy: str = "percentile"
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    last_ms: float = 0.0

    def __post_init__(self) -> None:
        self.modality = normalize_modality(self.modality)
        self.strategy = self.strategy.strip().lower()
        if self.strategy not in INFRARED_STRATEGIES:
            raise ValueError(f"Unsupported infrared strategy: {self.strategy!r}")

    def process(self, frame: np.ndarray) -> np.ndarray:
        started = perf_counter()
        output = preprocess_infrared_frame(
            frame,
            modality=self.modality,
            strategy=self.strategy,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_grid_size=self.clahe_grid_size,
        )
        self.last_ms = (perf_counter() - started) * 1000.0
        return output
