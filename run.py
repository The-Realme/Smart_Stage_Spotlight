#!/usr/bin/env python3
"""Launch the Stage Spotlight local dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from app import main


if __name__ == "__main__":
    print("=" * 64)
    print("STAGE SPOTLIGHT")
    print(f"Dashboard : http://127.0.0.1:{config.PORT}")
    print(f"Camera    : {config.CAMERA_SOURCE}")
    print(f"Preview   : {config.FRAME_WIDTH}x{config.FRAME_HEIGHT}")
    print(f"Model     : {config.MODEL_PATH}")
    print("=" * 64)
    main()
