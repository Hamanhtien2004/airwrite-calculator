"""Synthetic regression checks for tracking and disconnected handwriting."""

import unittest

import cv2
import numpy as np

from core.char_segmenter import (
    merge_overlapping_components,
    normalize_character,
    segment_characters,
)
from core.marker_tracker import MarkerTracker, StrokeRecorder


class MarkerTrackerTests(unittest.TestCase):
    def test_blue_marker_and_large_background_object(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (180, 180), (255, 0, 0), -1)
        cv2.circle(image, (320, 240), 12, (255, 0, 0), -1)
        tracker = MarkerTracker()
        self.assertEqual(tracker.track(image), (320, 240))
        self.assertTrue(150 < tracker.area < 3000)

    def test_non_blue_and_tiny_noise_are_rejected(self):
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(image, (40, 40), 15, (0, 0, 255), -1)
        cv2.circle(image, (100, 100), 3, (255, 0, 0), -1)
        self.assertIsNone(MarkerTracker().track(image))

    def test_ema_and_reset_after_loss(self):
        tracker = MarkerTracker(alpha=0.65)
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        cv2.circle(image, (40, 100), 12, (255, 0, 0), -1)
        self.assertEqual(tracker.track(image), (40, 100))
        image[:] = 0
        cv2.circle(image, (140, 100), 12, (255, 0, 0), -1)
        self.assertEqual(tracker.track(image), (105, 100))
        self.assertIsNone(tracker.track(np.zeros_like(image)))
        self.assertEqual(tracker.track(image), (140, 100))

    def test_invalid_hsv_is_rejected(self):
        with self.assertRaises(ValueError):
            MarkerTracker(lower=(130, 120, 70), upper=(95, 255, 255))


class StrokeRecorderTests(unittest.TestCase):
    def test_pen_hold_creates_a_new_stroke_without_a_bridge(self):
        recorder = StrokeRecorder()
        self.assertEqual(recorder.update((10, 10), now=0), ((10, 10), (10, 10)))
        self.assertEqual(recorder.update((20, 10), now=0.1), ((10, 10), (20, 10)))
        recorder.set_paused(True)
        self.assertIsNone(recorder.update((100, 100), now=0.2))
        recorder.set_paused(False)
        self.assertEqual(recorder.update((100, 100), now=0.3), ((100, 100), (100, 100)))
        self.assertEqual(len(recorder.strokes), 2)

    def test_loss_longer_than_350ms_ends_stroke(self):
        recorder = StrokeRecorder()
        recorder.update((10, 10), now=10)
        recorder.update(None, now=10.2)
        recorder.update(None, now=10.36)
        line = recorder.update((90, 90), now=10.37)
        self.assertEqual(line, ((90, 90), (90, 90)))
        self.assertEqual(len(recorder.strokes), 2)

    def test_capacity_and_clear(self):
        recorder = StrokeRecorder(max_points=2)
        recorder.update((0, 0), now=0)
        recorder.update((1, 0), now=0.1)
        self.assertTrue(recorder.full)
        self.assertIsNone(recorder.update((2, 0), now=0.2))
        recorder.clear()
        self.assertFalse(recorder.full)
        self.assertEqual(recorder.strokes, [])


class CharacterSegmenterTests(unittest.TestCase):
    def test_division_dots_merge_and_adjacent_digit_stays_separate(self):
        canvas = np.full((160, 240), 255, dtype=np.uint8)
        cv2.line(canvas, (30, 80), (90, 80), 0, 5)
        cv2.circle(canvas, (60, 45), 4, 0, -1)
        cv2.circle(canvas, (60, 115), 4, 0, -1)
        cv2.line(canvas, (160, 35), (160, 125), 0, 5)
        segments = segment_characters(canvas)
        self.assertEqual(len(segments), 2)
        self.assertGreater(segments[0].box[3], 70)
        self.assertEqual(segments[0].image.shape, (28, 28))
        self.assertLess(segments[0].box[0], segments[1].box[0])

    def test_equal_sign_merges_two_horizontal_components(self):
        canvas = np.full((100, 180), 255, dtype=np.uint8)
        cv2.line(canvas, (30, 30), (90, 30), 0, 3)
        cv2.line(canvas, (30, 65), (90, 65), 0, 3)
        self.assertEqual(len(segment_characters(canvas)), 1)

    def test_merge_checks_non_adjacent_components(self):
        boxes = [(0, 40, 80, 5), (10, 0, 3, 4), (30, 0, 10, 8)]
        self.assertEqual(merge_overlapping_components(boxes), [(0, 0, 80, 45)])

    def test_transitive_merge_revisits_an_earlier_pair(self):
        # The first two boxes alone do not merge. The third overlaps each,
        # bridging their disconnected strokes into one character box.
        boxes = [(0, 0, 10, 5), (6, 10, 10, 5), (4, 20, 10, 5)]
        self.assertEqual(merge_overlapping_components(boxes), [(0, 0, 16, 25)])

    def test_exactly_half_overlap_does_not_meet_strict_threshold(self):
        boxes = [(0, 0, 10, 5), (5, 20, 10, 5)]
        self.assertEqual(merge_overlapping_components(boxes), boxes)

    def test_blank_and_isolated_pixel_are_ignored(self):
        blank = np.full((100, 100), 255, dtype=np.uint8)
        self.assertEqual(segment_characters(blank), [])
        blank[50, 50] = 0
        self.assertEqual(segment_characters(blank), [])

    def test_minus_preserves_aspect_ratio_and_mass_center(self):
        image = normalize_character(np.full((3, 60), 255, dtype=np.uint8))
        ys, xs = np.nonzero(image)
        self.assertGreater(xs.max() - xs.min(), 4 * (ys.max() - ys.min()))
        moments = cv2.moments(image)
        self.assertAlmostEqual(moments["m10"] / moments["m00"], 13.5, delta=0.6)
        self.assertAlmostEqual(moments["m01"] / moments["m00"], 13.5, delta=0.6)

    def test_one_remains_tall_and_thin(self):
        image = normalize_character(np.full((70, 3), 255, dtype=np.uint8))
        ys, xs = np.nonzero(image)
        self.assertGreater(ys.max() - ys.min(), 4 * (xs.max() - xs.min()))

    def test_asymmetric_character_retains_ink_and_centers_mass(self):
        # Wide L-shaped handwriting puts the centroid far from box center;
        # translation should center its ink rather than merely its outer box.
        crop = np.zeros((80, 120), np.uint8)
        cv2.line(crop, (10, 10), (10, 70), 255, 6)
        cv2.line(crop, (10, 70), (100, 70), 255, 6)
        image = normalize_character(crop)
        moments = cv2.moments(image)
        self.assertGreater(moments["m00"], 0)
        self.assertAlmostEqual(moments["m10"] / moments["m00"], 13.5, delta=0.6)
        self.assertAlmostEqual(moments["m01"] / moments["m00"], 13.5, delta=0.6)
        ys, xs = np.nonzero(image)
        self.assertGreater(xs.max() - xs.min(), ys.max() - ys.min())


if __name__ == "__main__":
    unittest.main()
