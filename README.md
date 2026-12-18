# Stage Spotlight

Local web application that shows a USB webcam preview, detects people, and follows one person with a bounding box and centre reticle.

This is a software-only prototype. It does not drive servos, an ESP32, or a physical spotlight. The reticle is a marker on the preview.

The dashboard keeps the Obsidian Vanguard layout from Distress Monitor (Laksh Jalan, MIT). The vision pipeline is new. Face analysis, audio analysis, and distress scoring are not part of this project. See `NOTICE`.

## Run on Windows 11

From this folder:

```text
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/download_model.py
python run.py
```

Open http://127.0.0.1:5000 and choose **Start camera**.

Do not commit `.venv`. It is listed in `.gitignore`.

## Run on Raspberry Pi 5 (64-bit)

Use the same commands with `python3` and `source .venv/bin/activate`. The default camera index `0` is `/dev/video0` when OpenCV uses V4L2. That is the Zebronics ZEB-LIVE PRO on the Pi. The app asks for MJPEG at 1280×720. The Camera panel shows the mode the driver actually negotiated.

Final webcam checks and timing should be recorded on the Pi. A Windows laptop can use a different camera, so its frame rate is not the Pi result.

## Controls

- **Start / stop camera** opens one capture. Nothing else opens the webcam.
- **Start / stop detection** runs the person detector.
- **Start / stop tracking** selects one person and draws the reticle.
- **Reset target** drops the current id so the next person starts a new track.

While tracking is on:

- No person: `SEARCHING`
- A person is selected: `TRACKING`
- The person disappears briefly: `TARGET LOST`, then the marker is removed

If several people are visible, the track stays on the current person while the boxes still overlap. Otherwise the largest person near the centre is selected.

## Settings

Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `STAGE_CAMERA` | `0` | Camera index, or a device path such as `/dev/video0` |
| `STAGE_FRAME_WIDTH` | `1280` | Requested capture width |
| `STAGE_FRAME_HEIGHT` | `720` | Requested capture height |
| `STAGE_FRAME_FPS` | `30` | Requested capture rate |
| `STAGE_INFER_SIZE` | `640` | Square input of the bundled YOLOv8n file |
| `STAGE_CONF_THRESHOLD` | `0.40` | Minimum person score |
| `STAGE_PORT` | `5000` | Dashboard port |
| `STAGE_MODEL` | `models/yolov8n.onnx` | Weight file, relative to this project |

Paths are resolved from the project directory. There are no hard-coded Windows paths.

## Detector

Preferred model: YOLOv8n ONNX, person class only, OpenCV DNN on CPU. The same runtime is used on Windows and on the Pi. Weights are downloaded into `models/` and are not committed.

If the file is missing, OpenCV's HOG people detector is used instead. HOG is a full-body fallback so the preview still runs. It is not the detector to judge stage lighting with.

No model is trained in this project.

## Tests

```text
python -m unittest discover -s tests -v
```

## Layout

```text
app.py                  Flask routes
run.py                  Entry point
config.py               Environment settings
camera/capture.py       The only webcam owner
detection/detector.py   YOLOv8n ONNX, HOG fallback
tracking/tracker.py     One target, loss timeout
services/pipeline.py    Capture, detect, track, annotate
services/annotate.py    Box and reticle in frame pixels
templates, static       Dashboard
models                  Weights, kept out of git
evaluation/results.md   Measured timing, filled in on device
```

The box and reticle are drawn into the frame before it is encoded as MJPEG. The preview uses `object-fit: contain`, so resizing the panel does not crop the marker.
