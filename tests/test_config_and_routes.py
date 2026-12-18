import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from app import app


class ConfigTests(unittest.TestCase):
    def test_camera_index_and_device_path(self):
        self.assertEqual(config.parse_camera_source("0"), 0)
        self.assertEqual(config.parse_camera_source(" 2 "), 2)
        self.assertEqual(config.parse_camera_source("/dev/video0"), "/dev/video0")

    def test_relative_model_path_stays_inside_the_project(self):
        resolved = config.resolve_path("models/yolov8n.onnx")
        self.assertEqual(resolved, config.ROOT / "models" / "yolov8n.onnx")
        self.assertEqual(resolved.parent.name, "models")


class DashboardRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_dashboard_has_stage_content_only(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Stage Spotlight", page)
        self.assertIn("START CAMERA", page)
        lowered = page.lower()
        for banned in ("distress", "microphone", "caregiver", "grimace", "blink", "gesture"):
            self.assertNotIn(banned, lowered)

    def test_telemetry_before_workers_is_idle(self):
        response = self.client.get("/api/telemetry")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["tracking_state"], "CAMERA OFF")
        self.assertIn("selection_rule", payload)
        self.assertFalse(payload["camera_running"])

    def test_static_stylesheet_is_served(self):
        response = self.client.get("/static/css/dashboard.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Obsidian Vanguard", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
