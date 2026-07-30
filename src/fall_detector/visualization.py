from __future__ import annotations

import cv2
import numpy as np

from fall_detector.schemas import AlarmState, FallDecision, FrameResult, TrackedPose


SKELETON = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

STATE_COLORS = {
    AlarmState.NORMAL: (60, 200, 60),
    AlarmState.SUSPECT: (0, 210, 255),
    AlarmState.FALLING: (0, 120, 255),
    AlarmState.CONFIRMED: (30, 30, 230),
    AlarmState.RECOVERED: (220, 160, 40),
}


class Visualizer:
    def __init__(self, keypoint_confidence: float = 0.25) -> None:
        self.keypoint_confidence = float(keypoint_confidence)

    def _draw_pose(
        self,
        frame: np.ndarray,
        pose: TrackedPose,
        decision: FallDecision | None,
    ) -> None:
        state = decision.state if decision else AlarmState.NORMAL
        color = STATE_COLORS[state]
        x1, y1, x2, y2 = (int(round(value)) for value in pose.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        points = pose.keypoints
        for start, end in SKELETON:
            if start >= len(points) or end >= len(points):
                continue
            first = points[start]
            second = points[end]
            if (
                len(first) > 2
                and len(second) > 2
                and first[2] >= self.keypoint_confidence
                and second[2] >= self.keypoint_confidence
            ):
                cv2.line(
                    frame,
                    (int(first[0]), int(first[1])),
                    (int(second[0]), int(second[1])),
                    color,
                    2,
                    cv2.LINE_AA,
                )

        for point in points:
            confidence = float(point[2]) if len(point) > 2 else 1.0
            if confidence >= self.keypoint_confidence:
                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    3,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

        probability = decision.fall_probability if decision else 0.0
        label = (
            f"ID {pose.track_id} | {state.value} | fall {probability:.2f}"
        )
        text_y = max(20, y1 - 8)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    def draw(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        canvas = frame.copy()
        decisions = {item.track_id: item for item in result.decisions}
        for pose in result.tracked_poses:
            self._draw_pose(canvas, pose, decisions.get(pose.track_id))

        summary = (
            f"pose {result.inference_ms:.1f} ms | "
            f"total {result.total_ms:.1f} ms | "
            f"tracks {result.metadata.get('active_tracks', 0)}"
        )
        cv2.rectangle(canvas, (0, 0), (520, 32), (25, 25, 25), -1)
        cv2.putText(
            canvas,
            summary,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

        if any(
            decision.state is AlarmState.CONFIRMED
            for decision in result.decisions
        ):
            height, width = canvas.shape[:2]
            cv2.putText(
                canvas,
                "FALL ALERT",
                (max(10, width // 2 - 130), max(50, height // 8)),
                cv2.FONT_HERSHEY_DUPLEX,
                1.4,
                (20, 20, 240),
                3,
                cv2.LINE_AA,
            )
        return canvas
