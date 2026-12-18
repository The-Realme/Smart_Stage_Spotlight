/**
 * Stage Spotlight dashboard.
 * Polls /api/telemetry and sends the camera, detection, and tracking controls.
 * The bounding box and reticle are drawn into the MJPEG frame, so this file
 * only updates labels. The preview uses object-fit: contain, which keeps the
 * whole frame — and the marker — visible when the panel is resized.
 */
document.addEventListener("DOMContentLoaded", () => {
  const hudClock = document.getElementById("hud-clock");
  const dotTrack = document.getElementById("dot-track-status");
  const valTrack = document.getElementById("val-track-status");
  const dotCamera = document.getElementById("dot-camera-status");
  const valCamera = document.getElementById("val-camera-status");
  const valHeaderFps = document.getElementById("val-header-fps");
  const hudState = document.getElementById("hud-state");
  const hudTrackId = document.getElementById("hud-track-id");
  const hudConfidence = document.getElementById("hud-confidence");
  const hudLiveDot = document.getElementById("hud-live-dot");
  const valConfidence = document.getElementById("val-confidence");
  const valCenterX = document.getElementById("val-center-x");
  const valCenterY = document.getElementById("val-center-y");
  const valBoxSize = document.getElementById("val-box-size");
  const valInference = document.getElementById("val-inference");
  const valDetector = document.getElementById("val-detector");
  const valFps = document.getElementById("val-fps");
  const valStatusDisplay = document.getElementById("val-status-display");
  const valPersonCount = document.getElementById("val-person-count");
  const valSelectionRule = document.getElementById("val-selection-rule");
  const valCameraSource = document.getElementById("val-camera-source");
  const valCameraBackend = document.getElementById("val-camera-backend");
  const valRequestedSize = document.getElementById("val-requested-size");
  const valActualSize = document.getElementById("val-actual-size");
  const valPixelFormat = document.getElementById("val-pixel-format");
  const valDriverFps = document.getElementById("val-driver-fps");
  const warningBanner = document.getElementById("sensor-warning-banner");
  const warningText = document.getElementById("sensor-warning-text");
  const btnCamera = document.getElementById("btn-camera");
  const btnDetection = document.getElementById("btn-detection");
  const btnTracking = document.getElementById("btn-tracking");
  const btnReset = document.getElementById("btn-reset");
  const btnMaximize = document.getElementById("btn-maximize-stream");
  const btnExit = document.getElementById("btn-exit-theater");

  let polling = false;
  let cameraRunning = false;
  let detectionEnabled = true;
  let trackingEnabled = true;

  setInterval(() => {
    hudClock.textContent = new Date().toTimeString().split(" ")[0];
  }, 1000);

  function dash(value, digits) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits);
  }

  function titleCase(state) {
    if (!state) return "Camera off";
    return state.charAt(0) + state.slice(1).toLowerCase();
  }

  function applyStatus(state) {
    const tracking = state === "TRACKING";
    const lost = state === "TARGET LOST";
    const searching = state === "SEARCHING" || state === "DETECTING";
    dotTrack.className = tracking ? "pill-dot dot-online" : (lost ? "pill-dot dot-danger" : (searching ? "pill-dot dot-warning" : "pill-dot"));
    valTrack.textContent = state || "CAMERA OFF";
    hudState.textContent = state || "CAMERA OFF";
    valStatusDisplay.textContent = titleCase(state);
    valStatusDisplay.className = "status-display";
    if (tracking) valStatusDisplay.classList.add("state-tracking");
    else if (lost) valStatusDisplay.classList.add("state-lost");
    else if (searching) valStatusDisplay.classList.add("state-searching");
    hudLiveDot.classList.toggle("live", tracking || state === "DETECTING");
  }

  function updateUI(data) {
    cameraRunning = !!data.camera_running;
    detectionEnabled = data.detection_enabled !== false;
    trackingEnabled = data.tracking_enabled !== false;

    applyStatus(data.tracking_state);
    dotCamera.className = cameraRunning ? "pill-dot dot-online" : "pill-dot";
    valCamera.textContent = cameraRunning ? "LIVE" : "OFF";

    const fps = Number(data.fps || 0);
    valHeaderFps.textContent = fps.toFixed(1);
    valFps.textContent = fps.toFixed(1);

    hudTrackId.textContent = data.track_id == null ? "—" : String(data.track_id);
    hudConfidence.textContent = data.confidence == null ? "—" : Number(data.confidence).toFixed(2);
    valConfidence.textContent = data.confidence == null ? "—" : Number(data.confidence).toFixed(2);
    valCenterX.textContent = data.center ? dash(data.center.x, 0) : "—";
    valCenterY.textContent = data.center ? dash(data.center.y, 0) : "—";
    valBoxSize.textContent = data.bbox_size
      ? `${Math.round(data.bbox_size.width)} × ${Math.round(data.bbox_size.height)}`
      : "—";
    valInference.textContent = data.detection_enabled ? `${dash(data.inference_ms, 1)} ms` : "—";
    valDetector.textContent = data.detector ? data.detector.toUpperCase() : "Detector";

    const count = Number(data.person_count || 0);
    valPersonCount.textContent = `${count} ${count === 1 ? "PERSON" : "PEOPLE"}`;
    if (data.selection_rule) valSelectionRule.textContent = data.selection_rule;

    valCameraSource.textContent = data.camera_source || "0";
    valCameraBackend.textContent = data.camera_backend || "—";
    valRequestedSize.textContent = `${data.requested_width || "—"}×${data.requested_height || "—"}`;
    const actualW = data.capture_width || (data.frame && data.frame.width);
    const actualH = data.capture_height || (data.frame && data.frame.height);
    valActualSize.textContent = cameraRunning && actualW ? `${actualW}×${actualH}` : "—";
    valPixelFormat.textContent = data.pixel_format || "—";
    valDriverFps.textContent = data.reported_fps ? Number(data.reported_fps).toFixed(1) : "—";

    if (data.camera_error) {
      warningBanner.hidden = false;
      warningText.textContent = data.camera_error;
    } else {
      warningBanner.hidden = true;
    }

    btnCamera.textContent = cameraRunning ? "STOP CAMERA" : "START CAMERA";
    btnCamera.classList.toggle("active-online", cameraRunning);
    btnDetection.textContent = detectionEnabled ? "STOP DETECTION" : "START DETECTION";
    btnDetection.classList.toggle("active-online", detectionEnabled);
    btnTracking.textContent = trackingEnabled ? "STOP TRACKING" : "START TRACKING";
    btnTracking.classList.toggle("active-online", trackingEnabled);
  }

  async function pollTelemetry() {
    if (!polling) {
      polling = true;
      try {
        const response = await fetch("/api/telemetry");
        if (response.ok) updateUI(await response.json());
      } catch (error) {
        warningBanner.hidden = false;
        warningText.textContent = "The dashboard lost contact with the local server.";
      } finally {
        polling = false;
      }
    }
    setTimeout(pollTelemetry, 200);
  }
  pollTelemetry();

  async function postControl(url, button) {
    if (button) button.disabled = true;
    try {
      const response = await fetch(url, { method: "POST" });
      const payload = await response.json();
      if (payload.telemetry) updateUI(payload.telemetry);
      if (!response.ok && payload.message) {
        warningBanner.hidden = false;
        warningText.textContent = payload.message;
      }
    } catch (error) {
      warningBanner.hidden = false;
      warningText.textContent = "The control request did not reach the server.";
    } finally {
      if (button) button.disabled = false;
    }
  }

  btnCamera.addEventListener("click", () => {
    postControl(cameraRunning ? "/api/camera/stop" : "/api/camera/start", btnCamera);
  });
  btnDetection.addEventListener("click", () => {
    postControl(detectionEnabled ? "/api/detection/stop" : "/api/detection/start", btnDetection);
  });
  btnTracking.addEventListener("click", () => {
    postControl(trackingEnabled ? "/api/tracking/stop" : "/api/tracking/start", btnTracking);
  });
  btnReset.addEventListener("click", () => postControl("/api/tracking/reset", btnReset));

  btnMaximize.addEventListener("click", () => document.body.classList.add("stream-maximized"));
  btnExit.addEventListener("click", () => document.body.classList.remove("stream-maximized"));
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") document.body.classList.remove("stream-maximized");
  });
});
