"""Person detectors.

The preferred backend is a pretrained YOLOv8n ONNX model executed by OpenCV
DNN on CPU. Only the COCO ``person`` class is kept. The weight file is loaded
from disk and is not part of the source tree.

If that file is missing or cannot be loaded, the built-in OpenCV HOG people
detector is used so the rest of the application still runs. HOG is a weak
full-body baseline, not the detector we expect to keep after the Pi benchmark.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from tracking.tracker import Detection

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0


def letterbox(frame: np.ndarray, new_size: int) -> tuple[np.ndarray, float, int, int]:
    """Fit ``frame`` inside a square canvas without changing its aspect ratio."""
    height, width = frame.shape[:2]
    scale = min(new_size / max(height, 1), new_size / max(width, 1))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    pad_x = (new_size - resized_w) // 2
    pad_y = (new_size - resized_h) // 2
    canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
    return canvas, scale, pad_x, pad_y


def _nms_indices(indices) -> list[int]:
    if indices is None:
        return []
    array = np.array(indices).reshape(-1)
    return [int(item) for item in array]


def parse_yolov8_output(
    output: np.ndarray,
    *,
    scale: float,
    pad_x: int,
    pad_y: int,
    frame_width: int,
    frame_height: int,
    input_size: int,
    conf_threshold: float,
    iou_threshold: float,
    person_class_id: int = PERSON_CLASS_ID,
) -> list[Detection]:
    """Convert a YOLOv8 head into person boxes in the original frame.

    Supports the standard export layout ``(1, 4 + classes, N)`` and an
    end-to-end layout of rows ``(x1, y1, x2, y2, score, class)``.
    """
    prediction = np.squeeze(output)
    if prediction.size == 0 or prediction.ndim != 2:
        return []

    if prediction.shape[-1] == 6:
        return _parse_end_to_end(
            prediction,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_width=frame_width,
            frame_height=frame_height,
            input_size=input_size,
            conf_threshold=conf_threshold,
            person_class_id=person_class_id,
        )

    if prediction.shape[0] < prediction.shape[1] and prediction.shape[0] <= 128:
        prediction = prediction.T
    if prediction.shape[1] < 5:
        return []

    boxes = prediction[:, :4]
    class_scores = prediction[:, 4:]
    if person_class_id >= class_scores.shape[1]:
        return []
    scores = class_scores[:, person_class_id]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return []

    boxes = boxes[keep]
    scores = scores[keep]
    xywh: list[list[float]] = []
    detections: list[Detection] = []
    for (cx, cy, bw, bh), score in zip(boxes, scores):
        cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
        if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 1.5:
            cx *= input_size
            cy *= input_size
            bw *= input_size
            bh *= input_size
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale
        detection = _clip_detection(x1, y1, x2, y2, float(score), frame_width, frame_height)
        if detection is None:
            continue
        detections.append(detection)
        xywh.append([detection.x1, detection.y1, detection.x2 - detection.x1, detection.y2 - detection.y1])

    return _apply_nms(detections, xywh, scores_from(detections), conf_threshold, iou_threshold)


def scores_from(detections: list[Detection]) -> list[float]:
    return [item.confidence for item in detections]


def _parse_end_to_end(
    rows: np.ndarray,
    *,
    scale: float,
    pad_x: int,
    pad_y: int,
    frame_width: int,
    frame_height: int,
    input_size: int,
    conf_threshold: float,
    person_class_id: int,
) -> list[Detection]:
    detections: list[Detection] = []
    for x1, y1, x2, y2, score, class_id in rows:
        if int(class_id) != person_class_id or float(score) < conf_threshold:
            continue
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
            x1 *= input_size
            y1 *= input_size
            x2 *= input_size
            y2 *= input_size
        detection = _clip_detection(
            (x1 - pad_x) / scale,
            (y1 - pad_y) / scale,
            (x2 - pad_x) / scale,
            (y2 - pad_y) / scale,
            float(score),
            frame_width,
            frame_height,
        )
        if detection is not None:
            detections.append(detection)
    return detections


def _clip_detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    score: float,
    frame_width: int,
    frame_height: int,
) -> Detection | None:
    x1 = float(np.clip(x1, 0, max(frame_width - 1, 0)))
    y1 = float(np.clip(y1, 0, max(frame_height - 1, 0)))
    x2 = float(np.clip(x2, 0, max(frame_width - 1, 0)))
    y2 = float(np.clip(y2, 0, max(frame_height - 1, 0)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=score, class_name="person")


def _apply_nms(
    detections: list[Detection],
    xywh: list[list[float]],
    scores: list[float],
    conf_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    if not detections:
        return []
    indices = cv2.dnn.NMSBoxes(xywh, scores, conf_threshold, iou_threshold)
    chosen = _nms_indices(indices)
    if not chosen:
        return detections
    return [detections[index] for index in chosen if 0 <= index < len(detections)]


class YoloOnnxPersonDetector:
    name = "yolov8n"

    def __init__(self, model_path: Path, conf_threshold: float, iou_threshold: float, input_size: int):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.note = f"OpenCV DNN CPU, input {self.input_size}"

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        started = time.perf_counter()
        canvas, scale, pad_x, pad_y = letterbox(frame, self.input_size)
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        output = self._net.forward()
        if isinstance(output, (list, tuple)):
            output = output[0]
        height, width = frame.shape[:2]
        detections = parse_yolov8_output(
            output,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_width=width,
            frame_height=height,
            input_size=self.input_size,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return detections, elapsed_ms


class HogPersonDetector:
    name = "hog"

    def __init__(self):
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.note = "OpenCV HOG people detector (fallback, full-body baseline)"

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        started = time.perf_counter()
        height, width = frame.shape[:2]
        scale = 1.0
        if height > 480:
            scale = 480.0 / height
        resized_w = max(1, int(round(width * scale)))
        resized_h = max(1, int(round(height * scale)))
        small = frame if scale == 1.0 else cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        detections: list[Detection] = []
        if small.shape[0] >= 128 and small.shape[1] >= 64:
            rects, weights = self._hog.detectMultiScale(
                small,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05,
                hitThreshold=0.2,
            )
            for (x, y, w, h), weight in zip(rects, weights):
                score = float(np.ravel(weight)[0])
                confidence = float(1.0 - np.exp(-max(score, 0.0)))
                x1 = x / scale
                y1 = y / scale
                x2 = (x + w) / scale
                y2 = (y + h) / scale
                detection = _clip_detection(x1, y1, x2, y2, confidence, width, height)
                if detection is not None:
                    detections.append(detection)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return detections, elapsed_ms


def create_detector(model_path: Path, conf_threshold: float, iou_threshold: float, input_size: int):
    path = Path(model_path)
    if path.is_file():
        try:
            detector = YoloOnnxPersonDetector(path, conf_threshold, iou_threshold, input_size)
            logger.info("Person detector: %s (%s)", detector.name, path.name)
            return detector
        except Exception:
            logger.exception("Could not load %s; using the HOG fallback", path)
    else:
        logger.warning("Model file not found at %s; using the HOG fallback", path)
    return HogPersonDetector()
