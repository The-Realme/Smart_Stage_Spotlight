"""Single owner of the USB webcam.

Windows opens the device with DirectShow, then Media Foundation. Linux opens
it with V4L2 and requests MJPEG, which is the mode the Zebronics webcam
reports at 1280x720. Callers share frames from this object. They do not open
the camera again.
"""

from __future__ import annotations

import logging
import sys
import threading

import cv2

logger = logging.getLogger(__name__)


def fourcc_to_string(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    chars = []
    for shift in range(4):
        char = chr((code >> (8 * shift)) & 0xFF)
        if not char.isprintable():
            return None
        chars.append(char)
    text = "".join(chars).strip()
    return text or None


class CameraCapture:
    def __init__(self, source, width: int, height: int, fps: int):
        self.source = source
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.backend_name: str | None = None
        self.capture_width = 0
        self.capture_height = 0
        self.pixel_format: str | None = None
        self.reported_fps = 0.0
        self.last_error: str | None = None
        self._cap = None
        self._fail_count = 0
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                return True, "Camera already running"
            opened, message = self._open_unlocked()
            return opened, message

    def stop(self) -> None:
        with self._lock:
            self._release_unlocked()
            self.last_error = None

    def read(self):
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._fail_count += 1
                if self._fail_count >= 30:
                    self.last_error = "The camera stopped delivering frames."
                    self._release_unlocked()
                return False, None
            self._fail_count = 0
            self.last_error = None
            self.capture_width = int(frame.shape[1])
            self.capture_height = int(frame.shape[0])
            return True, frame.copy()

    def describe(self) -> dict:
        with self._lock:
            return {
                "running": self._cap is not None and self._cap.isOpened(),
                "backend": self.backend_name,
                "requested_width": self.requested_width,
                "requested_height": self.requested_height,
                "capture_width": self.capture_width,
                "capture_height": self.capture_height,
                "pixel_format": self.pixel_format,
                "reported_fps": self.reported_fps,
                "error": self.last_error,
                "source": self.source if isinstance(self.source, str) else str(self.source),
            }

    def _open_unlocked(self) -> tuple[bool, str]:
        self._release_unlocked()
        attempts = self._backend_attempts()
        errors = []
        for backend, backend_name in attempts:
            cap = cv2.VideoCapture(self.source, backend)
            if not cap.isOpened():
                cap.release()
                errors.append(f"{backend_name} did not open")
                continue
            self._configure(cap)
            frame = self._read_warmup(cap)
            if frame is None:
                cap.release()
                errors.append(f"{backend_name} opened but returned no frame")
                continue
            self._cap = cap
            self.backend_name = backend_name
            self.capture_width = int(frame.shape[1])
            self.capture_height = int(frame.shape[0])
            self.pixel_format = fourcc_to_string(cap.get(cv2.CAP_PROP_FOURCC))
            self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._fail_count = 0
            self.last_error = None
            message = (
                f"Camera open via {backend_name} at "
                f"{self.capture_width}x{self.capture_height}"
            )
            if self.pixel_format:
                message += f" {self.pixel_format}"
            logger.info(message)
            return True, message
        self.last_error = "Could not open the webcam. " + "; ".join(errors)
        logger.warning(self.last_error)
        return False, self.last_error

    def _backend_attempts(self) -> list[tuple[int, str]]:
        if sys.platform == "win32" and isinstance(self.source, int):
            return [(cv2.CAP_DSHOW, "dshow"), (cv2.CAP_MSMF, "msmf")]
        if sys.platform.startswith("linux"):
            return [(cv2.CAP_V4L2, "v4l2"), (cv2.CAP_ANY, "any")]
        return [(cv2.CAP_ANY, "any")]

    def _configure(self, cap) -> None:
        if sys.platform.startswith("linux") or sys.platform == "win32":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _read_warmup(self, cap):
        frame = None
        for _ in range(8):
            ok, grabbed = cap.read()
            if ok and grabbed is not None:
                frame = grabbed
                break
        return frame

    def _release_unlocked(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.backend_name = None
        self.pixel_format = None
        self.reported_fps = 0.0
