"""Camera frames to detections, one tracked target, and a preview JPEG.

The web server only reads the latest JPEG and the latest telemetry. This
thread is the only component that reads the camera.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2

import config
from camera.capture import CameraCapture
from detection.detector import create_detector
from services.annotate import annotate, make_status_frame
from tracking.tracker import (
    CAMERA_OFF,
    DETECTING,
    DETECTION_OFF,
    SEARCHING,
    SingleTargetTracker,
)

logger = logging.getLogger(__name__)


def empty_telemetry() -> dict:
    return {
        "camera_running": False,
        "camera_connected": False,
        "camera_error": None,
        "camera_backend": None,
        "camera_source": str(config.CAMERA_SOURCE),
        "requested_width": config.FRAME_WIDTH,
        "requested_height": config.FRAME_HEIGHT,
        "capture_width": 0,
        "capture_height": 0,
        "pixel_format": None,
        "reported_fps": 0.0,
        "frame": {"width": config.FRAME_WIDTH, "height": config.FRAME_HEIGHT},
        "detection_enabled": True,
        "tracking_enabled": True,
        "detector": None,
        "detector_note": None,
        "detected": False,
        "person_count": 0,
        "track_id": None,
        "class": "person",
        "confidence": None,
        "bbox": None,
        "center": None,
        "bbox_size": None,
        "tracking_state": CAMERA_OFF,
        "stale": False,
        "fps": 0.0,
        "inference_ms": 0.0,
        "selection_rule": config.SELECTION_RULE,
    }


def _box_payload(box):
    if box is None:
        return None, None, None
    x1, y1, x2, y2 = box
    bbox = {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)}
    center = {"x": round((x1 + x2) * 0.5, 1), "y": round((y1 + y2) * 0.5, 1)}
    size = {"width": round(x2 - x1, 1), "height": round(y2 - y1, 1)}
    return bbox, center, size


class Pipeline:
    def __init__(self):
        self.camera = CameraCapture(
            config.CAMERA_SOURCE,
            config.FRAME_WIDTH,
            config.FRAME_HEIGHT,
            config.FRAME_FPS,
        )
        self.detector = create_detector(
            config.MODEL_PATH,
            config.CONF_THRESHOLD,
            config.IOU_THRESHOLD,
            config.INFER_SIZE,
        )
        self.tracker = SingleTargetTracker(
            match_iou=config.TRACK_MATCH_IOU,
            lost_hold_seconds=config.LOST_HOLD_SECONDS,
            smoothing=config.TRACK_SMOOTHING,
        )
        self._detection_enabled = True
        self._tracking_enabled = True
        self._jpeg: bytes | None = None
        self._state = empty_telemetry()
        self._state["detector"] = self.detector.name
        self._state["detector_note"] = self.detector.note
        self._state["detection_enabled"] = True
        self._state["tracking_enabled"] = True
        self._jpeg_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps = 0.0
        self._last_finish = 0.0
        self._status_key: tuple | None = None
        self._publish_status_frame("Camera stopped", "Start the camera to open the preview.")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="stage-pipeline", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self.camera.stop()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def snapshot(self) -> dict:
        with self._state_lock:
            return dict(self._state)

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._jpeg

    def start_camera(self) -> tuple[bool, str]:
        ok, message = self.camera.start()
        if not ok:
            self._publish_status_frame("Camera unavailable", message)
            self._write_state(self._status_state(CAMERA_OFF, message))
        return ok, message

    def stop_camera(self) -> tuple[bool, str]:
        self.camera.stop()
        self.tracker.reset()
        self._fps = 0.0
        self._last_finish = 0.0
        self._publish_status_frame("Camera stopped", "Start the camera to open the preview.")
        self._write_state(self._status_state(CAMERA_OFF, None))
        return True, "Camera stopped"

    def set_detection(self, enabled: bool) -> None:
        with self._state_lock:
            self._detection_enabled = enabled
            self._state["detection_enabled"] = enabled

    def set_tracking(self, enabled: bool) -> None:
        with self._state_lock:
            self._tracking_enabled = enabled
            self._state["tracking_enabled"] = enabled
        if not enabled:
            self.tracker.reset()

    def reset_target(self) -> None:
        self.tracker.reset()

    def _flags(self) -> tuple[bool, bool]:
        with self._state_lock:
            return self._detection_enabled, self._tracking_enabled

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.camera.running:
                time.sleep(0.05)
                continue
            ok, frame = self.camera.read()
            if not ok or frame is None:
                description = self.camera.describe()
                if description["error"]:
                    self._publish_status_frame("Camera unavailable", description["error"])
                    self._write_state(self._status_state(CAMERA_OFF, description["error"]))
                time.sleep(0.05)
                continue
            try:
                self._process(frame)
            except Exception:
                logger.exception("Pipeline frame failed")
                time.sleep(0.05)

    def _process(self, frame) -> None:
        detection_enabled, tracking_enabled = self._flags()
        height, width = frame.shape[:2]
        detections = []
        inference_ms = 0.0
        if detection_enabled:
            detections, inference_ms = self.detector.detect(frame)
        if not detection_enabled:
            target = self.tracker.idle(DETECTION_OFF, 0)
        elif not tracking_enabled:
            target = self.tracker.idle(DETECTING, len(detections))
        else:
            target = self.tracker.update(detections, width, height)

        finished = time.perf_counter()
        if self._last_finish > 0:
            elapsed = finished - self._last_finish
            if 0 < elapsed < 1.0:
                instant = 1.0 / elapsed
                self._fps = instant if self._fps <= 0 else self._fps * 0.8 + instant * 0.2
        self._last_finish = finished

        annotate(frame, detections if detection_enabled else [], target, tracking_enabled and detection_enabled)
        self._publish_jpeg(frame)
        bbox, center, size = _box_payload(target.bbox if tracking_enabled else None)
        description = self.camera.describe()
        state = empty_telemetry()
        state.update(
            {
                "camera_running": True,
                "camera_connected": True,
                "camera_error": None,
                "camera_backend": description["backend"],
                "camera_source": description["source"],
                "requested_width": description["requested_width"],
                "requested_height": description["requested_height"],
                "capture_width": description["capture_width"],
                "capture_height": description["capture_height"],
                "pixel_format": description["pixel_format"],
                "reported_fps": round(description["reported_fps"], 2),
                "frame": {"width": width, "height": height},
                "detection_enabled": detection_enabled,
                "tracking_enabled": tracking_enabled,
                "detector": self.detector.name,
                "detector_note": self.detector.note,
                "detected": bool(target.detected) if tracking_enabled else bool(detections),
                "person_count": len(detections) if detection_enabled else 0,
                "track_id": target.track_id if tracking_enabled else None,
                "class": "person",
                "confidence": None if target.confidence is None or not tracking_enabled else round(target.confidence, 3),
                "bbox": bbox,
                "center": center,
                "bbox_size": size,
                "tracking_state": target.tracking_state if detection_enabled else DETECTION_OFF,
                "stale": bool(target.stale) if tracking_enabled else False,
                "fps": round(self._fps, 2),
                "inference_ms": round(inference_ms, 2),
                "selection_rule": config.SELECTION_RULE,
            }
        )
        if not tracking_enabled and detection_enabled:
            state["tracking_state"] = DETECTING if detections else SEARCHING
            state["detected"] = bool(detections)
        self._write_state(state)

    def _status_state(self, tracking_state: str, error: str | None) -> dict:
        detection_enabled, tracking_enabled = self._flags()
        description = self.camera.describe()
        state = empty_telemetry()
        state.update(
            {
                "camera_running": bool(description["running"]),
                "camera_connected": bool(description["running"]),
                "camera_error": error,
                "camera_backend": description["backend"],
                "camera_source": description["source"],
                "capture_width": description["capture_width"],
                "capture_height": description["capture_height"],
                "pixel_format": description["pixel_format"],
                "reported_fps": round(description["reported_fps"] or 0.0, 2),
                "detection_enabled": detection_enabled,
                "tracking_enabled": tracking_enabled,
                "detector": self.detector.name,
                "detector_note": self.detector.note,
                "tracking_state": tracking_state,
                "fps": 0.0,
                "inference_ms": 0.0,
            }
        )
        return state

    def _write_state(self, state: dict) -> None:
        with self._state_lock:
            self._state = state

    def _publish_jpeg(self, frame) -> None:
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
        if not ok:
            return
        with self._jpeg_lock:
            self._jpeg = buffer.tobytes()

    def _publish_status_frame(self, title: str, subtitle: str) -> None:
        key = (title, subtitle, config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if key == self._status_key and self._jpeg is not None:
            return
        self._status_key = key
        frame = make_status_frame(config.FRAME_WIDTH, config.FRAME_HEIGHT, title, subtitle)
        self._publish_jpeg(frame)
