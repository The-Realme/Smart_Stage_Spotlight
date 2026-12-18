# Model weights

`yolov8n.onnx` is downloaded by `python scripts/download_model.py`. It is a pretrained COCO YOLOv8n export (about 13 MB) and is listed in `.gitignore`.

The detector reads only the `person` class through OpenCV DNN on CPU. PyTorch and Ultralytics are not installed at runtime.

YOLOv8 weights are trained and published by Ultralytics under the AGPL-3.0 license. Review that license before redistributing the weight file. If the file is absent, Stage Spotlight falls back to OpenCV's built-in HOG people detector.

The checked-in ONNX from the reference distress-monitor project (face and hand models) is not used here.
