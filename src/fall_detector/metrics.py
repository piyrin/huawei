from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def confusion_matrix(
    targets: np.ndarray,
    predictions: np.ndarray,
    classes: int,
) -> np.ndarray:
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[int(target), int(prediction)] += 1
    return matrix


def classification_report(
    targets: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
) -> dict[str, object]:
    matrix = confusion_matrix(targets, predictions, len(labels))
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for index, label in enumerate(labels):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        support = int(matrix[index, :].sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        f1_values.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
        }
    accuracy = float(np.mean(targets == predictions)) if len(targets) else 0.0
    return {
        "samples": int(len(targets)),
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def binary_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float | int]:
    targets = np.asarray(targets, dtype=bool)
    predictions = np.asarray(predictions, dtype=bool)
    true_positive = int(np.sum(targets & predictions))
    false_positive = int(np.sum(~targets & predictions))
    false_negative = int(np.sum(targets & ~predictions))
    true_negative = int(np.sum(~targets & ~predictions))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def intervals_from_flags(
    timestamps: np.ndarray,
    flags: np.ndarray,
    *,
    max_gap: float,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    started: float | None = None
    previous: float | None = None
    for timestamp, flag in zip(timestamps, flags, strict=True):
        current = float(timestamp)
        if bool(flag):
            if started is None or (
                previous is not None and current - previous > max_gap
            ):
                if started is not None and previous is not None:
                    intervals.append((started, previous))
                started = current
            previous = current
        elif started is not None and previous is not None:
            intervals.append((started, previous))
            started = None
            previous = None
    if started is not None and previous is not None:
        intervals.append((started, previous))
    return intervals


def event_metrics(
    sources: Iterable[str],
    timestamps: np.ndarray,
    target_flags: np.ndarray,
    predicted_flags: np.ndarray,
    *,
    max_gap: float = 1.0,
    match_tolerance: float = 1.0,
) -> dict[str, object]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, source in enumerate(sources):
        grouped[str(source)].append(index)

    true_positive = 0
    false_positive = 0
    false_negative = 0
    delays: list[float] = []
    total_duration = 0.0
    details: dict[str, object] = {}
    for source, indices in sorted(grouped.items()):
        ordered = sorted(indices, key=lambda item: float(timestamps[item]))
        times = np.asarray([timestamps[index] for index in ordered], dtype=float)
        truth = np.asarray([target_flags[index] for index in ordered], dtype=bool)
        predicted = np.asarray(
            [predicted_flags[index] for index in ordered], dtype=bool
        )
        if len(times):
            total_duration += max(0.0, float(times[-1] - times[0]))
        true_events = intervals_from_flags(times, truth, max_gap=max_gap)
        predicted_events = intervals_from_flags(
            times,
            predicted,
            max_gap=max_gap,
        )
        matched_predictions: set[int] = set()
        matched_truth: set[int] = set()
        for truth_index, (truth_start, truth_end) in enumerate(true_events):
            for prediction_index, (prediction_start, prediction_end) in enumerate(
                predicted_events
            ):
                if prediction_index in matched_predictions:
                    continue
                overlaps = (
                    prediction_end >= truth_start - match_tolerance
                    and prediction_start <= truth_end + match_tolerance
                )
                if overlaps:
                    matched_truth.add(truth_index)
                    matched_predictions.add(prediction_index)
                    delays.append(max(0.0, prediction_start - truth_start))
                    break
        true_positive += len(matched_truth)
        false_negative += len(true_events) - len(matched_truth)
        false_positive += len(predicted_events) - len(matched_predictions)
        details[source] = {
            "ground_truth_events": true_events,
            "predicted_events": predicted_events,
            "true_positive": len(matched_truth),
            "false_positive": len(predicted_events) - len(matched_predictions),
            "false_negative": len(true_events) - len(matched_truth),
        }

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    hours = total_duration / 3600.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "false_alarms_per_hour": false_positive / max(hours, 1e-12),
        "evaluated_hours": hours,
        "mean_alarm_delay_s": float(np.mean(delays)) if delays else None,
        "p95_alarm_delay_s": (
            float(np.percentile(delays, 95)) if delays else None
        ),
        "sources": details,
    }
