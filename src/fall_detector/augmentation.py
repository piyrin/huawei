from __future__ import annotations

import cv2
import numpy as np


FRAME_VARIANTS = (
    "grayscale",
    "low_light",
    "contrast",
    "noise",
    "motion_blur",
    "occlusion",
)


def augment_frame(
    frame: np.ndarray,
    variant: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if variant == "original":
        return frame
    if variant == "grayscale":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if variant == "low_light":
        gamma = float(rng.uniform(1.8, 3.2))
        normalized = np.clip(frame.astype(np.float32) / 255.0, 0.0, 1.0)
        return np.clip(255.0 * np.power(normalized, gamma), 0, 255).astype(
            np.uint8
        )
    if variant == "contrast":
        alpha = float(rng.uniform(0.45, 0.75))
        beta = float(rng.uniform(-18.0, 8.0))
        return np.clip(frame.astype(np.float32) * alpha + beta, 0, 255).astype(
            np.uint8
        )
    if variant == "noise":
        sigma = float(rng.uniform(10.0, 24.0))
        noise = rng.normal(0.0, sigma, frame.shape).astype(np.float32)
        return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(
            np.uint8
        )
    if variant == "motion_blur":
        kernel_size = int(rng.choice([5, 7, 9]))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        if bool(rng.integers(0, 2)):
            kernel[kernel_size // 2, :] = 1.0 / kernel_size
        else:
            kernel[:, kernel_size // 2] = 1.0 / kernel_size
        return cv2.filter2D(frame, -1, kernel)
    if variant == "occlusion":
        output = frame.copy()
        height, width = output.shape[:2]
        box_width = int(width * rng.uniform(0.16, 0.30))
        box_height = int(height * rng.uniform(0.18, 0.36))
        x1 = int(rng.uniform(0.25, 0.65) * max(1, width - box_width))
        y1 = int(rng.uniform(0.25, 0.70) * max(1, height - box_height))
        output[y1 : y1 + box_height, x1 : x1 + box_width] = 0
        return output
    raise ValueError(f"Unsupported frame augmentation: {variant}")


def augment_pose_window(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    coordinate_jitter: float = 0.012,
    joint_dropout: float = 0.06,
    temporal_jitter: int = 1,
) -> np.ndarray:
    output = np.asarray(values, dtype=np.float32).copy()
    if output.ndim != 2 or output.shape[1] < 60:
        raise ValueError("Expected pose window shaped [time, >=60]")

    keypoints = output[:, :51].reshape(len(output), 17, 3)
    coordinate_noise = rng.normal(
        0.0,
        coordinate_jitter,
        size=keypoints[:, :, :2].shape,
    ).astype(np.float32)
    visible = keypoints[:, :, 2:3] > 0.0
    keypoints[:, :, :2] += coordinate_noise * visible
    dropped = rng.random((len(output), 17)) < joint_dropout
    keypoints[dropped] = 0.0
    keypoints[:, :, :2] = np.clip(keypoints[:, :, :2], -0.25, 1.25)
    keypoints[:, :, 2] = np.clip(keypoints[:, :, 2], 0.0, 1.0)
    output[:, :51] = keypoints.reshape(len(output), 51)

    if temporal_jitter > 0 and len(output) > 2:
        shift = int(rng.integers(-temporal_jitter, temporal_jitter + 1))
        if shift > 0:
            output[shift:] = output[:-shift]
            output[:shift] = output[shift]
        elif shift < 0:
            offset = -shift
            output[:-offset] = output[offset:]
            output[-offset:] = output[-offset - 1]

    extras_noise = rng.normal(0.0, 0.01, size=output[:, 51:57].shape)
    output[:, 51:57] += extras_noise.astype(np.float32)
    output[:, 57:60] = np.clip(output[:, 57:60], 0.0, 1.0)
    return output
