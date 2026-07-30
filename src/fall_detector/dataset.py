from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MANIFEST_FIELDS = (
    "dataset",
    "video_path",
    "subject_id",
    "camera_id",
    "modality",
    "start_time",
    "end_time",
    "raw_label",
    "label",
    "split",
)

LABELS = ("normal", "sit", "bend", "lie", "fall", "fallen")
MODALITIES = ("rgb", "nir", "thermal")
LABEL_PRIORITY = {
    "unknown": -1,
    "normal": 0,
    "bend": 1,
    "sit": 2,
    "lie": 3,
    "fallen": 4,
    "fall": 5,
}

_NORMAL = {"walk", "standing", "stand_up", "jump"}
_SIT = {"sit_down", "sitting"}
_BEND = {
    "kneel_down",
    "kneeling",
    "squat_down",
    "squatting",
    "crawl",
}
_LIE = {"lie_down", "lying"}
_BEND_PATH_HINTS = (
    "bend",
    "bending",
    "kneel",
    "pickup",
    "pick_up",
    "pick-up",
    "pickobject",
    "squat",
    "crawl",
)

_GMDCSA24_LABELS = {
    "bending": "bend",
    "drinking": "normal",
    "eating": "normal",
    "exercising": "normal",
    "fall": "fall",
    "falling": "fall",
    "kneeling": "bend",
    "lying": "lie",
    "picking": "bend",
    "picking object": "bend",
    "reading": "normal",
    "sitting": "sit",
    "sleeping": "lie",
    "squatting": "bend",
    "standing": "normal",
    "walking": "normal",
    "writing": "normal",
}


def normalize_split(value: str) -> str:
    normalized = value.strip().lower()
    aliases = {
        "validation": "val",
        "valid": "val",
        "dev": "val",
        "testing": "test",
        "training": "train",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {value!r}")
    return normalized


def normalize_modality(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "visible": "rgb",
        "visible_light": "rgb",
        "color": "rgb",
        "synthetic_rgb": "rgb",
        "infrared": "nir",
        "near_infrared": "nir",
        "near_ir": "nir",
        "far_infrared": "thermal",
        "far_ir": "thermal",
        "thermal_ir": "thermal",
        "long_wave_infrared": "thermal",
        "lwir": "thermal",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in MODALITIES:
        raise ValueError(
            f"Unsupported modality: {value!r}; expected one of {MODALITIES}"
        )
    return normalized


def map_omnifall_label(raw_label: str, video_path: str = "") -> str:
    label = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if label in _NORMAL:
        return "normal"
    if label in _SIT:
        return "sit"
    if label in _BEND:
        return "bend"
    if label in _LIE:
        return "lie"
    if label == "fall":
        return "fall"
    if label == "fallen":
        return "fallen"
    if label == "other":
        lowered_path = video_path.lower()
        if any(hint in lowered_path for hint in _BEND_PATH_HINTS):
            return "bend"
        return "normal"
    raise ValueError(f"Unsupported OmniFall label: {raw_label!r}")


def map_gmdcsa24_label(raw_label: str) -> str:
    """Map a declared GMDCSA24 action without silently accepting unknowns."""
    normalized = (
        raw_label.strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )
    normalized = normalized.split("(", 1)[0].strip()
    if normalized in _GMDCSA24_LABELS:
        return _GMDCSA24_LABELS[normalized]
    raise ValueError(f"Unsupported GMDCSA24 label: {raw_label!r}")


def map_urfd_posture(value: str | int, *, is_fall_sequence: bool) -> str:
    """Map official URFD posture metadata to image-only action labels.

    URFD posture metadata is permitted only as ground truth. It must never be
    appended to a feature vector or provided as an inference input.
    """
    posture = int(value)
    if posture == -1:
        return "normal"
    if posture == 0:
        return "fall"
    if posture == 1:
        return "fallen" if is_fall_sequence else "lie"
    raise ValueError(f"Unsupported URFD posture code: {value!r}")


def optional_float(value: str | float | int | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return float(text)


@dataclass(frozen=True, slots=True)
class ManifestRecord:
    dataset: str
    video_path: str
    subject_id: str
    camera_id: str
    modality: str
    start_time: float | None
    end_time: float | None
    raw_label: str
    label: str
    split: str

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "ManifestRecord":
        label = str(row.get("label", "")).strip().lower()
        raw_label = str(
            row.get("raw_label", row.get("action", label or "unknown"))
        ).strip()
        video_path = str(row.get("video_path", "")).strip()
        if not video_path:
            raise ValueError("Manifest row is missing video_path")
        if not label:
            label = map_omnifall_label(raw_label, video_path)
        if label not in LABELS:
            raise ValueError(f"Unsupported canonical label: {label!r}")
        return cls(
            dataset=str(row.get("dataset", "unknown")).strip() or "unknown",
            video_path=video_path,
            subject_id=str(row.get("subject_id", "")).strip(),
            camera_id=str(row.get("camera_id", "")).strip(),
            modality=normalize_modality(
                str(row.get("modality", "rgb")).strip() or "rgb"
            ),
            start_time=optional_float(row.get("start_time")),
            end_time=optional_float(row.get("end_time")),
            raw_label=raw_label,
            label=label,
            split=normalize_split(str(row.get("split", "train"))),
        )

    def to_row(self) -> dict[str, str]:
        return {
            "dataset": self.dataset,
            "video_path": self.video_path,
            "subject_id": self.subject_id,
            "camera_id": self.camera_id,
            "modality": self.modality,
            "start_time": (
                "" if self.start_time is None else f"{self.start_time:.6f}"
            ),
            "end_time": "" if self.end_time is None else f"{self.end_time:.6f}",
            "raw_label": self.raw_label,
            "label": self.label,
            "split": self.split,
        }


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [ManifestRecord.from_row(row) for row in csv.DictReader(handle)]


def write_manifest(
    path: str | Path,
    records: Iterable[ManifestRecord],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())


def group_by_video(
    records: Iterable[ManifestRecord],
) -> dict[tuple[str, str], list[ManifestRecord]]:
    grouped: dict[tuple[str, str], list[ManifestRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.dataset, record.video_path)].append(record)
    return dict(grouped)


def label_at_time(
    records: Iterable[ManifestRecord],
    timestamp: float,
) -> tuple[str, str]:
    """Return the highest-priority label active at a real-time timestamp.

    Segment starts are inclusive and segment ends are exclusive, which prevents
    a boundary frame from inheriting the action that just finished.
    """
    candidates: list[ManifestRecord] = []
    for record in records:
        start = 0.0 if record.start_time is None else max(0.0, record.start_time)
        end = float("inf") if record.end_time is None else record.end_time
        if start <= timestamp < end:
            candidates.append(record)
    if not candidates:
        return "unknown", "unknown"
    chosen = max(
        candidates,
        key=lambda item: (
            LABEL_PRIORITY.get(item.label, -1),
            item.start_time or 0.0,
        ),
    )
    return chosen.label, chosen.raw_label


def iter_window_bounds(
    frame_count: int,
    window_size: int,
    stride: int,
) -> Iterable[tuple[int, int]]:
    """Yield half-open window bounds without crossing the available frames."""
    if window_size < 2 or stride < 1:
        raise ValueError("window_size must be >= 2 and stride must be >= 1")
    for start in range(0, frame_count - window_size + 1, stride):
        yield start, start + window_size


def validate_manifest(
    records: Iterable[ManifestRecord],
    *,
    enforce_subject_disjoint: bool = False,
) -> dict[str, object]:
    rows = list(records)
    if not rows:
        raise ValueError("Manifest is empty")

    video_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    subject_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    label_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    modality_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for record in rows:
        video_splits[(record.dataset, record.video_path)].add(record.split)
        if record.subject_id:
            subject_splits[(record.dataset, record.subject_id)].add(record.split)
        label_counts[record.split][record.label] += 1
        modality_counts[record.split][record.modality] += 1

    leaking_videos = sorted(
        f"{dataset}:{video}"
        for (dataset, video), splits in video_splits.items()
        if len(splits) > 1
    )
    leaking_subjects = sorted(
        f"{dataset}:{subject}"
        for (dataset, subject), splits in subject_splits.items()
        if len(splits) > 1
    )
    if leaking_videos:
        preview = ", ".join(leaking_videos[:5])
        raise ValueError(f"Video split leakage detected: {preview}")
    if enforce_subject_disjoint and leaking_subjects:
        preview = ", ".join(leaking_subjects[:5])
        raise ValueError(f"Subject split leakage detected: {preview}")

    return {
        "records": len(rows),
        "videos": len(video_splits),
        "subjects": len(subject_splits),
        "subject_overlap": leaking_subjects,
        "label_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(label_counts.items())
        },
        "modality_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(modality_counts.items())
        },
    }
