#!/usr/bin/env python3
"""Time the person detector. This does not measure detection accuracy."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import config
from detection.detector import create_detector


def main() -> int:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if image_path is not None:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Could not read {image_path}", file=sys.stderr)
            return 1
    else:
        frame = np.full((720, 1280, 3), 127, dtype=np.uint8)

    detector = create_detector(config.MODEL_PATH, config.CONF_THRESHOLD, config.IOU_THRESHOLD, config.INFER_SIZE)
    detector.detect(frame)
    started = time.perf_counter()
    runs = 10
    last = []
    for _ in range(runs):
        last, _ = detector.detect(frame)
    elapsed = (time.perf_counter() - started) / runs
    print(f"detector={detector.name}")
    print(f"note={detector.note}")
    print(f"frame={frame.shape[1]}x{frame.shape[0]}")
    print(f"mean_ms={elapsed * 1000:.1f}")
    print(f"mean_fps={1.0 / elapsed:.2f}")
    print(f"people_on_last_frame={len(last)}")
    print("Accuracy is not measured by this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
