#!/usr/bin/env python3
"""Download the YOLOv8n ONNX weights used by the person detector.

The file is stored in models/ and is intentionally not part of the source
tree. OpenCV's DNN samples reference this same export.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "models" / "yolov8n.onnx"
URL = "https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.1.0/yolov8n.onnx"
SHA1 = "68f864475d06e2ec4037181052739f268eeac38d"


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if DESTINATION.is_file() and _sha1(DESTINATION) == SHA1:
        print(f"Model already present: {DESTINATION}")
        return 0

    print(f"Downloading {URL}")
    request = urllib.request.Request(URL, headers={"User-Agent": "stage-spotlight-model-fetch"})
    temporary = DESTINATION.with_suffix(".onnx.part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        print(f"Download failed: {exc}", file=sys.stderr)
        print("The app can still start with the OpenCV HOG fallback.", file=sys.stderr)
        return 1

    digest = _sha1(temporary)
    if digest != SHA1:
        temporary.unlink()
        print(f"Checksum mismatch: {digest}", file=sys.stderr)
        return 1
    temporary.replace(DESTINATION)
    print(f"Saved {DESTINATION} ({DESTINATION.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
