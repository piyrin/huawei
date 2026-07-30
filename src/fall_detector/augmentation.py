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
    "camera_shake",
    "compression",
    "downsample",
    "partial_exit",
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
    if variant == "camera_shake":
        height, width = frame.shape[:2]
        angle = float(rng.uniform(-7.0, 7.0))
        tx = float(rng.uniform(-0.05, 0.05) * width)
        ty = float(rng.uniform(-0.05, 0.05) * height)
        matrix = cv2.getRotationMatrix2D(
            (width * 0.5, height * 0.5),
            angle,
            1.0,
        )
        matrix[:, 2] += (tx, ty)
        return cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    if variant == "compression":
        quality = int(rng.integers(28, 61))
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not success:
            return frame.copy()
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded if decoded is not None else frame.copy()
    if variant == "downsample":
        height, width = frame.shape[:2]
        scale = float(rng.uniform(0.28, 0.55))
        reduced = cv2.resize(
            frame,
            (
                max(16, int(width * scale)),
                max(16, int(height * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(
            reduced,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
    if variant == "partial_exit":
        height, width = frame.shape[:2]
        shift = int(rng.uniform(0.18, 0.38) * width)
        if bool(rng.integers(0, 2)):
            shift = -shift
        matrix = np.asarray(
            [[1.0, 0.0, float(shift)], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
    raise ValueError(f"Unsupported frame augmentation: {variant}")


def augment_pose_window(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    profile: str = "legacy",
    coordinate_jitter: float = 0.012,
    joint_dropout: float = 0.06,
    temporal_jitter: int = 1,
) -> np.ndarray:
    output = np.asarray(values, dtype=np.float32).copy()
    if output.ndim != 2 or output.shape[1] < 60:
        raise ValueError("Expected pose window shaped [time, >=60]")
    if profile not in {"legacy", "robust"}:
        raise ValueError(f"Unsupported pose augmentation profile: {profile}")

    if profile == "robust" and len(output) > 3:
        # Resample inside the original causal window. This changes action speed
        # without introducing frames from after the labelled endpoint.
        target_times = np.arange(len(output), dtype=np.float32)
        center = (len(output) - 1) * 0.5
        scale = float(rng.uniform(0.84, 1.16))
        source_times = np.clip(
            (target_times - center) * scale + center,
            0.0,
            float(len(output) - 1),
        )
        warped = np.empty_like(output)
        for feature_index in range(output.shape[1]):
            warped[:, feature_index] = np.interp(
                source_times,
                target_times,
                output[:, feature_index],
            )
        output = warped
        output[:, 57:60] = (output[:, 57:60] >= 0.5).astype(np.float32)

        # Simulate a short frozen/interpolated run from tracking or decoding.
        if float(rng.random()) < 0.45:
            missing_length = int(rng.integers(1, min(4, len(output) - 1)))
            missing_start = int(
                rng.integers(1, max(2, len(output) - missing_length))
            )
            output[missing_start : missing_start + missing_length] = output[
                missing_start - 1
            ]

    keypoints = output[:, :51].reshape(len(output), 17, 3)
    jitter = coordinate_jitter * (1.25 if profile == "robust" else 1.0)
    coordinate_noise = rng.normal(
        0.0,
        jitter,
        size=keypoints[:, :, :2].shape,
    ).astype(np.float32)
    visible = keypoints[:, :, 2:3] > 0.0
    keypoints[:, :, :2] += coordinate_noise * visible
    dropout = joint_dropout * (1.20 if profile == "robust" else 1.0)
    dropped = rng.random((len(output), 17)) < dropout
    keypoints[dropped] = 0.0

    if profile == "robust":
        joint_groups = (
            np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
            np.asarray([5, 7, 9], dtype=np.int64),
            np.asarray([6, 8, 10], dtype=np.int64),
            np.asarray([11, 13, 15], dtype=np.int64),
            np.asarray([12, 14, 16], dtype=np.int64),
            np.asarray([5, 6, 11, 12], dtype=np.int64),
        )
        if float(rng.random()) < 0.75:
            span_length = int(
                rng.integers(
                    max(2, len(output) // 8),
                    max(3, len(output) // 3 + 1),
                )
            )
            span_start = int(
                rng.integers(0, max(1, len(output) - span_length + 1))
            )
            group = joint_groups[int(rng.integers(0, len(joint_groups)))]
            keypoints[span_start : span_start + span_length, group] = 0.0

        if float(rng.random()) < 0.70:
            span_length = int(
                rng.integers(
                    max(2, len(output) // 6),
                    max(3, len(output) // 2 + 1),
                )
            )
            span_start = int(
                rng.integers(0, max(1, len(output) - span_length + 1))
            )
            group = joint_groups[int(rng.integers(0, len(joint_groups)))]
            attenuation = float(rng.uniform(0.25, 0.70))
            selected = keypoints[
                span_start : span_start + span_length,
                group,
            ]
            selected[:, :, 2] *= attenuation
            low_confidence = selected[:, :, 2] < 0.25
            selected[:, :, :2][low_confidence] = 0.0

        # Small camera/track drift is shared across visible joints and time.
        drift_end = rng.uniform(-0.035, 0.035, size=(1, 1, 2)).astype(
            np.float32
        )
        drift = np.linspace(
            0.0,
            1.0,
            len(output),
            dtype=np.float32,
        ).reshape(-1, 1, 1)
        keypoints[:, :, :2] += drift * drift_end * (
            keypoints[:, :, 2:3] > 0.0
        )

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

    extras_sigma = 0.014 if profile == "robust" else 0.01
    extras_noise = rng.normal(
        0.0,
        extras_sigma,
        size=output[:, 51:57].shape,
    )
    output[:, 51:57] += extras_noise.astype(np.float32)
    output[:, 57:60] = np.clip(output[:, 57:60], 0.0, 1.0)
    if output.shape[1] > 60:
        motion = output[:, 60:]
        if profile == "robust" and float(rng.random()) < 0.35:
            # Modality/branch dropout prevents the classifier from relying on
            # thermal appearance or pose evidence exclusively.
            if bool(rng.integers(0, 2)):
                motion[:] = 0.0
            else:
                keypoints[:] = 0.0
                output[:, :51] = keypoints.reshape(len(output), 51)
        motion += rng.normal(0.0, 0.015, size=motion.shape).astype(np.float32)
        output[:, 60:] = motion
    return output
