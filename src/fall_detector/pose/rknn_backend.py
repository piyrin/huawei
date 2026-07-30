from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from fall_detector.pose.base import PoseBackend
from fall_detector.schemas import PoseDetection


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    scale: float
    offset_x: int
    offset_y: int
    input_width: int
    input_height: int
    original_width: int
    original_height: int


def letterbox_rgb(
    frame: np.ndarray,
    image_size: int,
    fill_value: int = 56,
) -> tuple[np.ndarray, LetterboxTransform]:
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("RKNN pose input must be a BGR image with 3 channels")
    original_height, original_width = frame.shape[:2]
    scale = min(image_size / original_width, image_size / original_height)
    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))
    resized = cv2.resize(
        frame[:, :, :3],
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    canvas = np.full(
        (image_size, image_size, 3),
        int(fill_value),
        dtype=np.uint8,
    )
    offset_x = (image_size - resized_width) // 2
    offset_y = (image_size - resized_height) // 2
    canvas[
        offset_y : offset_y + resized_height,
        offset_x : offset_x + resized_width,
    ] = resized
    transform = LetterboxTransform(
        scale=float(scale),
        offset_x=offset_x,
        offset_y=offset_y,
        input_width=image_size,
        input_height=image_size,
        original_width=original_width,
        original_height=original_height,
    )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), transform


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(values: np.ndarray, axis: int) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=axis, keepdims=True)


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    left_top = np.maximum(box[:2], boxes[:, :2])
    right_bottom = np.minimum(box[2:], boxes[:, 2:])
    size = np.clip(right_bottom - left_top, 0.0, None)
    intersection = size[:, 0] * size[:, 1]
    box_area = max(0.0, float(box[2] - box[0])) * max(
        0.0, float(box[3] - box[1])
    )
    boxes_area = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )
    union = box_area + boxes_area - intersection
    return intersection / np.maximum(union, 1e-6)


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    while len(order):
        current = int(order[0])
        kept.append(current)
        if len(order) == 1:
            break
        remaining = order[1:]
        order = remaining[_box_iou(boxes[current], boxes[remaining]) <= threshold]
    return kept


def _normalize_head(head: np.ndarray) -> np.ndarray:
    values = np.asarray(head, dtype=np.float32)
    if values.ndim == 3:
        values = values[None, ...]
    if values.ndim != 4 or values.shape[0] != 1:
        raise ValueError(f"Unexpected RKNN detection head shape: {values.shape}")
    if values.shape[1] == 65:
        return values
    if values.shape[-1] == 65:
        return np.transpose(values, (0, 3, 1, 2))
    raise ValueError(
        "Rockchip YOLOv8-pose detection heads must have 65 channels; "
        f"received {values.shape}"
    )


def _normalize_keypoints(keypoints: np.ndarray, anchors: int) -> np.ndarray:
    values = np.asarray(keypoints, dtype=np.float32)
    values = np.squeeze(values, axis=0) if values.ndim >= 3 and values.shape[0] == 1 else values
    if values.ndim == 3 and values.shape[0] == 17 and values.shape[1] == 3:
        values = values.reshape(51, -1)
    elif values.ndim == 3 and values.shape[-1] == 51:
        values = np.moveaxis(values, -1, 0).reshape(51, -1)
    elif values.ndim == 2 and values.shape[1] == 51:
        values = values.T
    if values.ndim != 2 or values.shape[0] != 51:
        raise ValueError(
            "Rockchip YOLOv8-pose keypoint output must be [1,51,N] "
            f"or an equivalent layout; received {np.asarray(keypoints).shape}"
        )
    if values.shape[1] != anchors:
        raise ValueError(
            f"Keypoint anchors ({values.shape[1]}) do not match heads ({anchors})"
        )
    return values


def decode_rknn_pose_outputs(
    outputs: list[np.ndarray] | tuple[np.ndarray, ...],
    transform: LetterboxTransform,
    *,
    confidence: float = 0.25,
    nms_threshold: float = 0.45,
) -> list[PoseDetection]:
    if len(outputs) != 4:
        raise ValueError(
            "Expected the Rockchip-optimized YOLOv8-pose layout with "
            "three detection heads and one keypoint tensor"
        )
    heads = [_normalize_head(item) for item in outputs[:3]]
    heads.sort(key=lambda item: item.shape[2], reverse=True)
    anchor_count = sum(int(head.shape[2] * head.shape[3]) for head in heads)
    keypoints = _normalize_keypoints(outputs[3], anchor_count)

    all_boxes: list[np.ndarray] = []
    all_scores: list[float] = []
    all_keypoints: list[np.ndarray] = []
    anchor_offset = 0
    bins = np.arange(16, dtype=np.float32)

    for head in heads:
        _, _, grid_height, grid_width = head.shape
        if transform.input_width % grid_width != 0:
            raise ValueError(
                f"Input size {transform.input_width} is not divisible by "
                f"head width {grid_width}"
            )
        stride = transform.input_width / grid_width
        flattened = head.reshape(65, -1)
        scores = _sigmoid(flattened[64])
        candidates = np.flatnonzero(scores >= confidence)
        for anchor_index in candidates:
            row = int(anchor_index // grid_width)
            column = int(anchor_index % grid_width)
            distribution = flattened[:64, anchor_index].reshape(4, 16)
            distances = (_softmax(distribution, axis=1) * bins).sum(axis=1)
            center_x = column + 0.5
            center_y = row + 0.5
            box = np.asarray(
                [
                    (center_x - distances[0]) * stride,
                    (center_y - distances[1]) * stride,
                    (center_x + distances[2]) * stride,
                    (center_y + distances[3]) * stride,
                ],
                dtype=np.float32,
            )
            points = keypoints[
                :,
                anchor_offset + int(anchor_index),
            ].reshape(17, 3).copy()
            if np.any((points[:, 2] < 0.0) | (points[:, 2] > 1.0)):
                points[:, 2] = _sigmoid(points[:, 2])
            all_boxes.append(box)
            all_scores.append(float(scores[anchor_index]))
            all_keypoints.append(points)
        anchor_offset += grid_height * grid_width

    if not all_boxes:
        return []
    boxes = np.stack(all_boxes)
    scores_array = np.asarray(all_scores, dtype=np.float32)
    kept = non_max_suppression(boxes, scores_array, nms_threshold)
    detections: list[PoseDetection] = []
    for index in kept:
        box = boxes[index].copy()
        points = all_keypoints[index].copy()
        box[[0, 2]] = (box[[0, 2]] - transform.offset_x) / transform.scale
        box[[1, 3]] = (box[[1, 3]] - transform.offset_y) / transform.scale
        points[:, 0] = (points[:, 0] - transform.offset_x) / transform.scale
        points[:, 1] = (points[:, 1] - transform.offset_y) / transform.scale
        box[[0, 2]] = np.clip(box[[0, 2]], 0, transform.original_width - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, transform.original_height - 1)
        points[:, 0] = np.clip(
            points[:, 0], 0, transform.original_width - 1
        )
        points[:, 1] = np.clip(
            points[:, 1], 0, transform.original_height - 1
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append(
            PoseDetection(
                bbox=box.astype(np.float32),
                keypoints=points.astype(np.float32),
                score=float(scores_array[index]),
            )
        )
    return detections


class RknnPoseBackend(PoseBackend):
    """RKNNLite backend for Rockchip's optimized YOLOv8n-pose graph."""

    def __init__(
        self,
        model_path: str | Path,
        image_size: int = 640,
        confidence: float = 0.25,
        nms_threshold: float = 0.45,
        target: str = "rk3588",
        runtime: Any | None = None,
    ) -> None:
        if runtime is None:
            try:
                from rknnlite.api import RKNNLite
            except ImportError as exc:
                raise RuntimeError(
                    "rknn-toolkit-lite2 is required on the Rockchip target device"
                ) from exc
            runtime = RKNNLite()

        self._runtime = runtime
        self.model_path = str(model_path)
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.nms_threshold = float(nms_threshold)
        self.target = target
        self.last_timings_ms: dict[str, float] = {}
        self._closed = False

        load_code = self._runtime.load_rknn(self.model_path)
        if load_code != 0:
            raise RuntimeError(f"Failed to load RKNN model: {self.model_path}")
        init_code = self._runtime.init_runtime()
        if init_code != 0:
            raise RuntimeError(f"Failed to initialize RKNN runtime: {init_code}")

    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        preprocess_started = perf_counter()
        input_image, transform = letterbox_rgb(frame, self.image_size)
        preprocess_ms = (perf_counter() - preprocess_started) * 1000.0

        inference_started = perf_counter()
        outputs = self._runtime.inference(inputs=[input_image])
        inference_ms = (perf_counter() - inference_started) * 1000.0
        if outputs is None:
            raise RuntimeError("RKNN runtime returned no outputs")

        postprocess_started = perf_counter()
        detections = decode_rknn_pose_outputs(
            outputs,
            transform,
            confidence=self.confidence,
            nms_threshold=self.nms_threshold,
        )
        postprocess_ms = (perf_counter() - postprocess_started) * 1000.0
        self.last_timings_ms = {
            "preprocess": preprocess_ms,
            "npu_inference": inference_ms,
            "postprocess": postprocess_ms,
        }
        return detections

    def runtime_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "target": self.target,
            "model_path": self.model_path,
            "image_size": self.image_size,
        }
        version_method = getattr(self._runtime, "get_sdk_version", None)
        if callable(version_method):
            try:
                metadata["sdk_version"] = version_method()
            except Exception as exc:  # pragma: no cover - board-specific
                metadata["sdk_version_error"] = str(exc)
        return metadata

    def close(self) -> None:
        if not self._closed:
            self._runtime.release()
            self._closed = True
