import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.tracker import SEARCHING, TARGET_LOST, TRACKING, Detection, SingleTargetTracker


def person(x1, y1, x2, y2, confidence=0.9):
    return Detection(x1, y1, x2, y2, confidence)


class TrackerTests(unittest.TestCase):
    def test_no_person_is_searching(self):
        tracker = SingleTargetTracker(lost_hold_seconds=0.7)
        state = tracker.update([], 1280, 720, now=10.0)
        self.assertEqual(state.tracking_state, SEARCHING)
        self.assertIsNone(state.bbox)
        self.assertFalse(state.detected)

    def test_one_person_starts_a_track(self):
        tracker = SingleTargetTracker()
        state = tracker.update([person(100, 80, 300, 500)], 1280, 720, now=1.0)
        self.assertEqual(state.tracking_state, TRACKING)
        self.assertEqual(state.track_id, 1)
        self.assertTrue(state.detected)
        self.assertAlmostEqual(state.center[0], 200, delta=1)
        self.assertAlmostEqual(state.center[1], 290, delta=1)

    def test_overlap_keeps_the_same_id(self):
        tracker = SingleTargetTracker(smoothing=1.0)
        tracker.update([person(100, 80, 300, 500)], 1280, 720, now=1.0)
        state = tracker.update([person(110, 90, 310, 510)], 1280, 720, now=1.1)
        self.assertEqual(state.track_id, 1)
        self.assertEqual(state.tracking_state, TRACKING)

    def test_brief_loss_then_clear(self):
        tracker = SingleTargetTracker(lost_hold_seconds=0.5, smoothing=1.0)
        tracker.update([person(100, 80, 300, 500)], 1280, 720, now=1.0)
        lost = tracker.update([], 1280, 720, now=1.2)
        self.assertEqual(lost.tracking_state, TARGET_LOST)
        self.assertTrue(lost.stale)
        self.assertIsNotNone(lost.bbox)
        cleared = tracker.update([], 1280, 720, now=1.8)
        self.assertEqual(cleared.tracking_state, SEARCHING)
        self.assertIsNone(cleared.bbox)

    def test_reacquire_during_hold_keeps_id(self):
        tracker = SingleTargetTracker(lost_hold_seconds=0.5, smoothing=1.0)
        tracker.update([person(100, 80, 300, 500)], 1280, 720, now=1.0)
        tracker.update([], 1280, 720, now=1.2)
        back = tracker.update([person(120, 100, 320, 520)], 1280, 720, now=1.4)
        self.assertEqual(back.track_id, 1)
        self.assertEqual(back.tracking_state, TRACKING)

    def test_two_people_prefer_the_current_target(self):
        tracker = SingleTargetTracker(smoothing=1.0)
        tracker.update([person(400, 100, 700, 650, 0.95)], 1280, 720, now=1.0)
        state = tracker.update(
            [
                person(20, 20, 500, 700, 0.99),
                person(420, 110, 710, 660, 0.80),
            ],
            1280,
            720,
            now=1.2,
        )
        self.assertEqual(state.track_id, 1)
        self.assertGreater(state.center[0], 400)

    def test_reset_issues_a_new_id(self):
        tracker = SingleTargetTracker(smoothing=1.0)
        tracker.update([person(100, 80, 300, 500)], 1280, 720, now=1.0)
        tracker.reset()
        state = tracker.update([person(100, 80, 300, 500)], 1280, 720, now=2.0)
        self.assertEqual(state.track_id, 2)


if __name__ == "__main__":
    unittest.main()
