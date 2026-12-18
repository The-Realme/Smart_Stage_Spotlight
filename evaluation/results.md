# Evaluation notes

No accuracy claim is made here. Precision, recall, F1, and mAP need a labelled set of stage footage, which this project does not include yet.

The person detector is pretrained YOLOv8n (COCO), person class only, run with OpenCV DNN on CPU. Input size is 640×640 with letterboxing. The tracker is a single-target overlap tracker, not a learned re-identification model.

## What still has to be measured on the Raspberry Pi 5

Record these with the Zebronics camera at the negotiated 1280×720 MJPEG mode:

- Capture size and pixel format shown in the Camera panel
- Inference time and processing FPS while a person walks, stands, and leaves the frame
- CPU and memory while the preview is open
- Cases that fail: dim light, backlight, coloured stage light, partial occlusion, more than one person, fast movement

Windows laptop timings, if any are added below, describe the development machine only. They are not the Pi result.

## Windows development smoke test

Pending the first local run.
