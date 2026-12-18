"""Runtime settings shared by the camera, detector, and web server.

Values come from environment variables so the same code runs on Windows 11
and on Raspberry Pi OS. Paths are resolved from this file's directory, not
from the process working directory and not from a hard-coded drive letter.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SELECTION_RULE = (
    "One target. Keep the current person while the new box still overlaps them. "
    "Otherwise select the largest person near the centre of the frame."
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def parse_camera_source(raw: str):
    """Return an integer device index, or a device path string.

    ``0`` is the first camera on Windows and ``/dev/video0`` on Linux when
    OpenCV is opened with the V4L2 backend. A path is left unchanged.
    """
    text = raw.strip()
    if text.isdigit():
        return int(text)
    return text


def resolve_path(raw: str) -> Path:
    path = Path(raw.strip())
    if not path.is_absolute():
        path = ROOT / path
    return path


CAMERA_SOURCE = parse_camera_source(os.environ.get("STAGE_CAMERA", "0"))
FRAME_WIDTH = _env_int("STAGE_FRAME_WIDTH", 1280)
FRAME_HEIGHT = _env_int("STAGE_FRAME_HEIGHT", 720)
FRAME_FPS = _env_int("STAGE_FRAME_FPS", 30)
INFER_SIZE = _env_int("STAGE_INFER_SIZE", 640)
CONF_THRESHOLD = _env_float("STAGE_CONF_THRESHOLD", 0.40)
IOU_THRESHOLD = _env_float("STAGE_IOU_THRESHOLD", 0.45)
TRACK_MATCH_IOU = _env_float("STAGE_TRACK_IOU", 0.30)
LOST_HOLD_SECONDS = _env_float("STAGE_LOST_HOLD_SECONDS", 0.7)
TRACK_SMOOTHING = _env_float("STAGE_TRACK_SMOOTHING", 0.55)
JPEG_QUALITY = _env_int("STAGE_JPEG_QUALITY", 70)
HOST = os.environ.get("STAGE_HOST", "0.0.0.0").strip() or "0.0.0.0"
PORT = _env_int("STAGE_PORT", 5000)
MODEL_PATH = resolve_path(os.environ.get("STAGE_MODEL", "models/yolov8n.onnx"))
PERSON_CLASS_ID = 0
