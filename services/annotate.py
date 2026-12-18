"""Draw the person box and centre reticle in frame coordinates.

The marker is painted before the frame is encoded, so it stays aligned with
the picture when the browser scales the preview. It is a visual target in the
page, not a physical spotlight aim point.
"""

from __future__ import annotations

import cv2
import numpy as np

from tracking.tracker import TARGET_LOST, TRACKING, Detection, TargetState

CYAN = (249, 232, 103)
AMBER = (36, 191, 251)
WHITE = (229, 226, 225)
MUTED = (114, 116, 120)
INK = (14, 14, 14)


def annotate(
    frame: np.ndarray,
    detections: list[Detection],
    target: TargetState,
    tracking_enabled: bool,
) -> np.ndarray:
    output = frame
    selected = target.bbox if tracking_enabled and target.bbox is not None else None
    for detection in detections:
        if selected is not None and _overlaps(detection, selected):
            continue
        _rectangle(output, detection.as_box(), MUTED, 1)
    if selected is not None and target.tracking_state in (TRACKING, TARGET_LOST):
        color = CYAN if target.tracking_state == TRACKING else AMBER
        _rectangle(output, selected, color, 2)
        if target.center is not None and target.tracking_state == TRACKING:
            _reticle(output, target.center, color)
        label = _label(target)
        _tag(output, selected, label, color)
    return output


def make_status_frame(width: int, height: int, title: str, subtitle: str = "") -> np.ndarray:
    frame = np.full((max(height, 2), max(width, 2), 3), 14, dtype=np.uint8)
    cv2.putText(frame, title, (48, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(
            frame,
            subtitle[:90],
            (48, height // 2 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            MUTED,
            1,
            cv2.LINE_AA,
        )
    return frame


def _overlaps(detection: Detection, box: tuple[float, float, float, float]) -> bool:
    dx = min(detection.x2, box[2]) - max(detection.x1, box[0])
    dy = min(detection.y2, box[3]) - max(detection.y1, box[1])
    return dx > 0 and dy > 0


def _rectangle(frame: np.ndarray, box: tuple[float, float, float, float], color, thickness: int) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def _reticle(frame: np.ndarray, center: tuple[float, float], color) -> None:
    cx, cy = int(round(center[0])), int(round(center[1]))
    gap = 7
    arm = 18
    cv2.line(frame, (cx - arm, cy), (cx - gap, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx + gap, cy), (cx + arm, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - arm), (cx, cy - gap), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx, cy + gap), (cx, cy + arm), color, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 14, color, 1, cv2.LINE_AA)


def _label(target: TargetState) -> str:
    if target.tracking_state == TARGET_LOST:
        return f"ID {target.track_id}  TARGET LOST"
    confidence = "" if target.confidence is None else f"  {target.confidence:.2f}"
    return f"ID {target.track_id}{confidence}"


def _tag(frame: np.ndarray, box: tuple[float, float, float, float], text: str, color) -> None:
    x1, y1 = int(round(box[0])), int(round(box[1]))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(0, y1 - height - 10)
    cv2.rectangle(frame, (x1, top), (x1 + width + 12, top + height + baseline + 8), INK, -1)
    cv2.putText(frame, text, (x1 + 6, top + height + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
