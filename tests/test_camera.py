"""Exercise camera-worker failure paths and bounded-frame delivery without hardware."""

import unittest
from unittest.mock import patch

import numpy as np

from core.camera import CameraStream


class FakeCapture:
    def __init__(self, frames=(), opened=True, fps=0, read_error=None):
        self.frames = list(frames)
        self.opened = opened
        self.fps = fps
        self.read_error = read_error
        self.released = False
        self.settings = []
        self.reads = 0

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.settings.append((key, value))
        return True

    def get(self, key):
        return self.fps

    def read(self):
        self.reads += 1
        if self.read_error is not None:
            raise self.read_error
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class RecordingStopEvent:
    """Capture requested pacing intervals without sleeping in tests."""

    def __init__(self):
        self.stopped = False
        self.waits = []

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, duration):
        self.waits.append(duration)
        return self.stopped


class CameraStreamTests(unittest.TestCase):
    def test_actual_worker_handles_open_failure_and_releases_capture(self):
        capture = FakeCapture(opened=False)
        stream = CameraStream(0)
        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            stream.start()
            stream.thread.join(timeout=2)
        self.assertFalse(stream.thread.is_alive())
        self.assertFalse(stream.running)
        self.assertIn("Không mở được camera", stream.status)
        self.assertTrue(capture.released)
        self.assertIsNone(stream.latest())

    def test_constructor_exception_is_caught_inside_worker(self):
        stream = CameraStream(0)
        with patch("core.camera.cv2.VideoCapture", side_effect=RuntimeError("driver unavailable")):
            stream.start()
            stream.thread.join(timeout=2)
        self.assertFalse(stream.thread.is_alive())
        self.assertFalse(stream.running)
        self.assertIn("driver unavailable", stream.status)
        self.assertIsNone(stream.latest())

    def test_read_exception_reports_failure_and_releases_capture(self):
        capture = FakeCapture(read_error=RuntimeError("device removed"))
        stream = CameraStream(0)
        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            stream._read()
        self.assertFalse(stream.running)
        self.assertTrue(capture.released)
        self.assertIn("device removed", stream.status)

    def test_queue_keeps_only_latest_frame_and_consumes_once(self):
        frames = [np.full((3, 4, 3), index, np.uint8) for index in range(5)]
        capture = FakeCapture(frames=frames)
        stream = CameraStream(0)
        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            stream._read()
        self.assertEqual(stream.frames.maxsize, 1)
        self.assertEqual(stream.frames.qsize(), 1)
        frame, timestamp = stream.latest()
        np.testing.assert_array_equal(frame, frames[-1])
        self.assertGreater(timestamp, 0)
        self.assertIsNone(stream.latest())
        self.assertTrue(capture.released)
        self.assertIn("Mất kết nối camera", stream.status)

    def test_video_uses_source_fps_for_pacing_and_eof_status(self):
        frames = [np.zeros((3, 4, 3), np.uint8) for _ in range(2)]
        capture = FakeCapture(frames=frames, fps=25)
        stream = CameraStream("recording.mp4")
        stop = RecordingStopEvent()
        stream._stop = stop
        with patch("core.camera.cv2.VideoCapture", return_value=capture), patch("core.camera.time.monotonic", return_value=10):
            stream._read()
        self.assertEqual(len(stop.waits), 2)
        self.assertTrue(all(abs(duration - 0.04) < 1e-9 for duration in stop.waits))
        self.assertEqual(stream.status, "Đã hết video.")
        self.assertTrue(capture.released)

    def test_live_camera_does_not_add_video_playback_delay(self):
        capture = FakeCapture(frames=[np.zeros((3, 4, 3), np.uint8)], fps=30)
        stream = CameraStream(0)
        stop = RecordingStopEvent()
        stream._stop = stop
        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            stream._read()
        self.assertEqual(stop.waits, [])

    def test_close_signals_stop_without_reading_more_frames(self):
        capture = FakeCapture(frames=[np.zeros((3, 4, 3), np.uint8)])
        stream = CameraStream(0)
        stream.close()
        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            stream._read()
        self.assertTrue(stream._stop.is_set())
        self.assertEqual(capture.reads, 0)
        self.assertFalse(stream.running)
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
