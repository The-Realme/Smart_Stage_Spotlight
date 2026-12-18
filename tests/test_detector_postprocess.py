import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detection.detector import parse_yolov8_output


class YoloParseTests(unittest.TestCase):
    def test_person_box_maps_back_to_the_frame(self):
        prediction = np.zeros((1, 84, 2), dtype=np.float32)
        prediction[0, 0, 0] = 320
        prediction[0, 1, 0] = 320
        prediction[0, 2, 0] = 100
        prediction[0, 3, 0] = 200
        prediction[0, 4, 0] = 0.92
        prediction[0, 4, 1] = 0.10

        found = parse_yolov8_output(
            prediction,
            scale=1.0,
            pad_x=0,
            pad_y=0,
            frame_width=640,
            frame_height=640,
            input_size=640,
            conf_threshold=0.4,
            iou_threshold=0.45,
        )
        self.assertEqual(len(found), 1)
        box = found[0]
        self.assertAlmostEqual(box.x1, 270, delta=1)
        self.assertAlmostEqual(box.y1, 220, delta=1)
        self.assertAlmostEqual(box.x2, 370, delta=1)
        self.assertAlmostEqual(box.y2, 420, delta=1)
        self.assertAlmostEqual(box.confidence, 0.92, places=2)
        self.assertEqual(box.class_name, "person")

    def test_letterbox_padding_is_removed(self):
        prediction = np.zeros((1, 84, 1), dtype=np.float32)
        prediction[0, 0, 0] = 320
        prediction[0, 1, 0] = 320
        prediction[0, 2, 0] = 64
        prediction[0, 3, 0] = 64
        prediction[0, 4, 0] = 0.8
        found = parse_yolov8_output(
            prediction,
            scale=0.5,
            pad_x=20,
            pad_y=10,
            frame_width=1200,
            frame_height=1200,
            input_size=640,
            conf_threshold=0.4,
            iou_threshold=0.45,
        )
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].x1, (320 - 32 - 20) / 0.5, delta=1)
        self.assertAlmostEqual(found[0].y1, (320 - 32 - 10) / 0.5, delta=1)

    def test_non_person_class_is_ignored(self):
        prediction = np.zeros((1, 84, 1), dtype=np.float32)
        prediction[0, 0, 0] = 100
        prediction[0, 1, 0] = 100
        prediction[0, 2, 0] = 40
        prediction[0, 3, 0] = 80
        prediction[0, 5, 0] = 0.99
        found = parse_yolov8_output(
            prediction,
            scale=1.0,
            pad_x=0,
            pad_y=0,
            frame_width=640,
            frame_height=640,
            input_size=640,
            conf_threshold=0.4,
            iou_threshold=0.45,
        )
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
