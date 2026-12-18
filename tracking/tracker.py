"""Select and follow one person across frames.

The first milestone tracks a single target. Identity stays with the current
person while a new detection still overlaps that box. If nothing overlaps,
the largest detection near the frame centre is chosen and given a new id.
A short timeout reports TARGET LOST, then the marker is cleared so a stale
pointer is not left on screen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass


SEARCHING = "SEARCHING"
TRACKING = "TRACKING"
TARGET_LOST = "TARGET LOST"
CAMERA_OFF = "CAMERA OFF"
DETECTION_OFF = "DETECTION OFF"
DETECTING = "DETECTING"


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str = "person"

    def as_box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class TargetState:
    detected: bool
    track_id: int | None
    confidence: float | None
    bbox: tuple[float, float, float, float] | None
    center: tuple[float, float] | None
    tracking_state: str
    person_count: int
    stale: bool = False


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _smooth(previous: tuple[float, float, float, float], current: tuple[float, float, float, float], alpha: float) -> tuple[float, float, float, float]:
    return tuple(p * (1.0 - alpha) + c * alpha for p, c in zip(previous, current))  # type: ignore[return-value]


class SingleTargetTracker:
    def __init__(self, match_iou: float = 0.30, lost_hold_seconds: float = 0.7, smoothing: float = 0.55):
        self.match_iou = match_iou
        self.lost_hold_seconds = lost_hold_seconds
        self.smoothing = smoothing
        self._next_id = 1
        self._track_id: int | None = None
        self._bbox: tuple[float, float, float, float] | None = None
        self._confidence: float | None = None
        self._lost_since: float | None = None

    def reset(self) -> None:
        self._track_id = None
        self._bbox = None
        self._confidence = None
        self._lost_since = None

    def idle(self, state: str, person_count: int = 0) -> TargetState:
        return TargetState(
            detected=False,
            track_id=None,
            confidence=None,
            bbox=None,
            center=None,
            tracking_state=state,
            person_count=person_count,
            stale=False,
        )

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float | None = None,
    ) -> TargetState:
        moment = time.monotonic() if now is None else now
        people = [d for d in detections if d.class_name == "person" and d.area > 1.0]
        if not people:
            return self._mark_missing(moment, person_count=0)

        chosen = self._select(people, frame_width, frame_height)
        self._lost_since = None
        box = chosen.as_box()
        if self._bbox is not None and iou(self._bbox, box) >= self.match_iou and self._track_id is not None:
            box = _smooth(self._bbox, box, self.smoothing)
        else:
            self._track_id = self._next_id
            self._next_id += 1
        self._bbox = box
        self._confidence = chosen.confidence
        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        return TargetState(
            detected=True,
            track_id=self._track_id,
            confidence=self._confidence,
            bbox=box,
            center=(cx, cy),
            tracking_state=TRACKING,
            person_count=len(people),
            stale=False,
        )

    def _mark_missing(self, moment: float, person_count: int) -> TargetState:
        if self._bbox is None or self._track_id is None:
            self._lost_since = None
            return self.idle(SEARCHING, person_count)
        if self._lost_since is None:
            self._lost_since = moment
        held_for = moment - self._lost_since
        if held_for <= self.lost_hold_seconds:
            box = self._bbox
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            return TargetState(
                detected=False,
                track_id=self._track_id,
                confidence=self._confidence,
                bbox=box,
                center=(cx, cy),
                tracking_state=TARGET_LOST,
                person_count=person_count,
                stale=True,
            )
        self.reset()
        return self.idle(SEARCHING, person_count)

    def _select(self, people: list[Detection], frame_width: int, frame_height: int) -> Detection:
        def score(det: Detection) -> float:
            continuity = 0.0
            if self._bbox is not None:
                overlap = iou(self._bbox, det.as_box())
                if overlap >= self.match_iou:
                    continuity = 1.0 + overlap * 4.0
            cx, cy = det.center
            if frame_width <= 0 or frame_height <= 0:
                central = 1.0
            else:
                dx = abs(cx - frame_width * 0.5) / (frame_width * 0.5)
                dy = abs(cy - frame_height * 0.5) / (frame_height * 0.5)
                central = max(0.0, 1.0 - (dx * dx + dy * dy) ** 0.5)
            return det.area * (0.65 + 0.35 * central) * (1.0 + continuity)

        return max(people, key=score)
