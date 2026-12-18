"""Local Stage Spotlight dashboard.

Flask serves the page, one MJPEG preview, and a JSON telemetry snapshot.
The vision pipeline runs on a background thread and is the only camera owner.
"""

from __future__ import annotations

import logging
import threading
import time

from flask import Flask, Response, jsonify, render_template

from services.pipeline import Pipeline, empty_telemetry

logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", template_folder="templates")
pipeline: Pipeline | None = None
_pipeline_lock = threading.Lock()


def start_background_workers() -> Pipeline:
    global pipeline
    with _pipeline_lock:
        if pipeline is None:
            pipeline = Pipeline()
            pipeline.start()
        return pipeline


def _current() -> Pipeline | None:
    return pipeline


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
    )


@app.route("/api/telemetry")
def get_telemetry():
    current = _current()
    if current is None:
        return jsonify(empty_telemetry())
    return jsonify(current.snapshot())


@app.route("/api/camera/start", methods=["POST"])
def start_camera():
    current = _current()
    if current is None:
        return jsonify({"status": "error", "message": "Pipeline is not running"}), 503
    ok, message = current.start_camera()
    status = "ok" if ok else "error"
    code = 200 if ok else 503
    return jsonify({"status": status, "message": message, "telemetry": current.snapshot()}), code


@app.route("/api/camera/stop", methods=["POST"])
def stop_camera():
    current = _current()
    if current is None:
        return jsonify({"status": "error", "message": "Pipeline is not running"}), 503
    ok, message = current.stop_camera()
    return jsonify({"status": "ok" if ok else "error", "message": message, "telemetry": current.snapshot()})


@app.route("/api/detection/start", methods=["POST"])
def start_detection():
    return _set_flag("detection", True)


@app.route("/api/detection/stop", methods=["POST"])
def stop_detection():
    return _set_flag("detection", False)


@app.route("/api/tracking/start", methods=["POST"])
def start_tracking():
    return _set_flag("tracking", True)


@app.route("/api/tracking/stop", methods=["POST"])
def stop_tracking():
    return _set_flag("tracking", False)


@app.route("/api/tracking/reset", methods=["POST"])
def reset_tracking():
    current = _current()
    if current is None:
        return jsonify({"status": "error", "message": "Pipeline is not running"}), 503
    current.reset_target()
    return jsonify({"status": "ok", "message": "Target reset", "telemetry": current.snapshot()})


def _set_flag(name: str, enabled: bool):
    current = _current()
    if current is None:
        return jsonify({"status": "error", "message": "Pipeline is not running"}), 503
    if name == "detection":
        current.set_detection(enabled)
    else:
        current.set_tracking(enabled)
    return jsonify({"status": "ok", "telemetry": current.snapshot()})


def _mjpeg_frames():
    while True:
        current = _current()
        frame = current.latest_jpeg() if current is not None else None
        if frame is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.03)


def main() -> None:
    import config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    worker = start_background_workers()
    import atexit

    atexit.register(worker.close)
    logger.info("Stage Spotlight dashboard: http://127.0.0.1:%s", config.PORT)
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
