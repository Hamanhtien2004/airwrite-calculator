"""Tk interaction regressions; no physical camera or trained model is required.

These tests create real widgets and image objects. Recognition workers and camera
devices are controlled fixtures so timing, snapshots and failures are repeatable.
"""

from collections import deque
from concurrent.futures import Future
import gc
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from core.math_recognizer import Prediction, RecognitionResult
from main_app import AirWritingApp


class ControlledPredictor:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.snapshot = None

    def predict_and_solve(self, image):
        self.snapshot = image
        self.started.set()
        if not self.release.wait(5):
            raise RuntimeError("Test worker did not receive release signal")
        return RecognitionResult(
            predictions=[Prediction("25+14", .85), Prediction("25-14", .1)],
            result="39", boxes=[(10, 10, 100, 100)], inference_ms=7.5,
        )


class FakeStream:
    def __init__(self, source=0, alive=True):
        self.source = source
        self.alive = alive
        self.thread = SimpleNamespace(is_alive=lambda: self.alive)
        self.status = "Camera device disconnected"
        self.packets = deque()
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def latest(self):
        return self.packets.popleft() if self.packets else None

    def close(self):
        self.closed = True
        self.alive = False


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Tk variables in destroyed-window reference cycles must be collected
        # on the main thread, never by a later test's inference executor.
        cls.gc_was_enabled = gc.isenabled()
        gc.disable()

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        if cls.gc_was_enabled:
            gc.enable()

    def setUp(self):
        self.releases = []
        self.directory = tempfile.TemporaryDirectory()
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.directory.cleanup()
            self.skipTest("A Tk display is required: {}".format(exc))
        self.root.withdraw()
        self.app = AirWritingApp(
            self.root, model_path=Path(self.directory.name) / "missing.pth"
        )
        # Consume the actual failed model-load future through the GUI loop.
        future = self.app.future
        try:
            future.result(timeout=5)
        except RuntimeError:
            pass
        self.app.update_loop()
        self.root.update_idletasks()

    def tearDown(self):
        for event in self.releases:
            event.set()
        if hasattr(self, "app") and not self.app._closed:
            self.app.executor.shutdown(wait=True, cancel_futures=True)
            for callback in self.root.tk.call("after", "info"):
                self.root.after_cancel(callback)
            self.app.close()
        self.directory.cleanup()

    def _key(self, value):
        return SimpleNamespace(keysym=value)

    def _draw(self):
        self.app._draw_line(((80, 100), (80, 220)))

    def _blocked_recognition(self):
        self._draw()
        predictor = ControlledPredictor()
        self.releases.append(predictor.release)
        self.app.predictor = predictor
        self.app.run_recognition()
        self.assertTrue(predictor.started.wait(2), "Recognition worker did not start")
        return predictor

    def test_held_space_and_p_are_idempotent_and_overlap(self):
        with patch.object(self.app, "_in_entry", return_value=False):
            self.app._key_down(self._key("space"))
            self.app._key_down(self._key("space"))  # OS key repeat
            self.assertTrue(self.app.recorder.paused)
            self.assertEqual(self.app.held, {"space"})
            self.app._key_down(self._key("P"))
            self.app._key_up(self._key("space"))
            self.assertTrue(self.app.recorder.paused)
            self.app._key_up(self._key("p"))
            self.assertFalse(self.app.recorder.paused)
            self.assertEqual(self.app.held, set())

    def test_manual_pause_persists_after_keyboard_release(self):
        self.app.paused.set(True)
        with patch.object(self.app, "_in_entry", return_value=False):
            self.app._key_down(self._key("space"))
            self.app._key_up(self._key("space"))
        self.assertTrue(self.app.recorder.paused)
        self.app.paused.set(False)
        self.app._sync_pause()
        self.assertFalse(self.app.recorder.paused)

    def test_text_entry_does_not_pause_or_clear_drawing(self):
        self._draw()
        before = self.app.traced.copy()
        with patch.object(self.app, "_in_entry", return_value=True):
            self.assertIsNone(self.app._key_down(self._key("p")))
            self.app._clear_key(self._key("c"))
        self.assertEqual(self.app.held, set())
        self.assertFalse(self.app.recorder.paused)
        np.testing.assert_array_equal(self.app.traced, before)

    def test_focus_loss_releases_held_keys_without_changing_manual_pause(self):
        self.app.held.add("space")
        self.app._sync_pause()
        with patch.object(self.root, "focus_displayof", return_value=None):
            self.app._clear_holds_if_unfocused()
        self.assertFalse(self.app.recorder.paused)
        self.assertEqual(self.app.held, set())

    def test_missing_model_keeps_drawing_and_manual_calculator_usable(self):
        self.assertIsNone(self.app.predictor)
        self._draw()
        self.assertLess(np.min(self.app.traced), 255)
        self.app.run_recognition()
        self.assertIsNone(self.app.future)
        self.assertEqual(self.app.predictions, [])
        self.app.expression.set("25+14")
        self.app.calculate()
        self.assertEqual(self.app.result_text.get(), "= 39")

    def test_calculator_displays_friendly_error_and_valid_result(self):
        for expression in ("1/0", "1+", "__import__('os')"):
            self.app.expression.set(expression)
            self.app.calculate()
            self.assertFalse(self.app.result_text.get().startswith("= "))
        self.app.expression.set("12×8")
        self.app.calculate()
        self.assertEqual(self.app.result_text.get(), "= 96")

    def test_worker_uses_snapshot_and_cleared_canvas_rejects_stale_results(self):
        predictor = self._blocked_recognition()
        original = predictor.snapshot.copy()
        self.assertFalse(np.shares_memory(self.app.traced, predictor.snapshot))
        self.app.clear_canvas()
        np.testing.assert_array_equal(predictor.snapshot, original)
        predictor.release.set()
        self.app.future.result(timeout=2)
        self.app.update_loop()
        self.assertEqual(self.app.predictions, [])
        self.assertEqual(self.app.expression.get(), "")
        self.assertEqual(self.app.last_boxes, [])
        self.assertEqual(np.min(self.app.traced), 255)

    def test_new_stroke_rejects_completed_result_for_an_old_revision(self):
        predictor = self._blocked_recognition()
        self.app._draw_line(((200, 100), (200, 220)))
        predictor.release.set()
        self.app.future.result(timeout=2)
        self.app.update_loop()
        self.assertEqual(self.app.predictions, [])
        self.assertEqual(self.app.expression.get(), "")

    def test_current_worker_result_updates_predictions_and_can_select_alternative(self):
        predictor = self._blocked_recognition()
        predictor.release.set()
        self.app.future.result(timeout=2)
        self.app.update_loop()
        self.assertEqual(self.app.expression.get(), "25+14")
        self.assertEqual(self.app.result_text.get(), "= 39")
        self.assertEqual(self.app.last_boxes, [(10, 10, 100, 100)])
        self.app.select_prediction(1)
        self.assertEqual(self.app.expression.get(), "25-14")
        self.assertEqual(self.app.result_text.get(), "= 11")

    def test_repeated_recognition_does_not_queue_duplicate_workers(self):
        predictor = self._blocked_recognition()
        current = self.app.future
        self.app.run_recognition()
        self.assertIs(self.app.future, current)
        predictor.release.set()
        current.result(timeout=2)

    def test_clear_resets_results_recorder_and_mouse_drag_state(self):
        self._draw()
        self.app.recorder.update((50, 50), 1.0)
        self.app.mouse_active = True
        self.app.mouse_previous = (100, 100)
        self.app._sync_pause()
        self.app.expression.set("3+4")
        self.app.calculate()
        self.app.clear_canvas()
        self.assertEqual(self.app.recorder.strokes, [])
        self.assertEqual(np.min(self.app.traced), 255)
        self.assertEqual(self.app.expression.get(), "")
        self.assertIsNone(self.app.mouse_previous)
        self.assertFalse(self.app.mouse_active)
        self.assertFalse(self.app.recorder.paused)

    def test_camera_failure_can_reconnect_and_discards_stale_frame(self):
        failed = FakeStream(alive=False)
        replacement = FakeStream()
        self.app.camera_frame = np.ones((480, 640, 3), dtype=np.uint8)
        # Simulate a prior marker so a reconnect must also reset smoothing.
        blue = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(blue, (100, 100), 12, (255, 0, 0), -1)
        self.app.tracker.track(blue)
        with patch("main_app.CameraStream", side_effect=[failed, replacement]):
            self.app.toggle_camera()
            self.app.update_loop()
            self.assertIsNone(self.app.stream)
            self.assertIsNone(self.app.camera_frame)
            self.assertIsNone(self.app.tracker.raw_point)
            self.assertEqual(self.app.camera_status.get(), failed.status)
            self.app.toggle_camera()
            self.assertIs(self.app.stream, replacement)
            self.assertTrue(replacement.started)
            self.app.toggle_camera()
            self.assertTrue(replacement.closed)
            self.assertIsNone(self.app.stream)

    def test_camera_frame_creates_stroke_and_trace_overlay(self):
        stream = FakeStream()
        blue = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(blue, (100, 100), 12, (255, 0, 0), -1)
        stream.packets.append((blue, 1.0))
        self.app.stream = stream
        self.app.update_loop()
        # Mirroring maps x=100 to x=539 in a 640-pixel image.
        self.assertLess(self.app.traced[100, 539], 160)
        self.assertEqual(tuple(self.app.camera_frame[100, 539]), (20, 225, 255))
        self.assertEqual(self.app.recorder.point_count, 1)

    def test_undo_preserves_order_when_mouse_and_camera_strokes_are_mixed(self):
        self.app._remember_stroke()
        self.app._draw_line(((60, 70), (60, 190)))
        mouse_only = self.app.traced.copy()
        stream = FakeStream()
        blue = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(blue, (100, 100), 12, (255, 0, 0), -1)
        stream.packets.append((blue, 1.0))
        self.app.stream = stream
        self.app.update_loop()
        self.assertFalse(np.array_equal(mouse_only, self.app.traced))
        self.app.undo()
        np.testing.assert_array_equal(self.app.traced, mouse_only)
        self.app.undo()
        self.assertEqual(np.min(self.app.traced), 255)

    def test_stopped_drag_does_not_resume_painting_without_new_press(self):
        self.app.clear_canvas()
        with patch.object(self.app, "_mouse_point", return_value=(400, 200)):
            self.app._mouse_move(SimpleNamespace(x=100, y=100))
        self.assertEqual(np.min(self.app.traced), 255)

    def test_manual_expression_edit_is_not_overwritten_by_late_recognition(self):
        predictor = self._blocked_recognition()
        self.app.expression.set("12*8")
        self.app.calculate()
        predictor.release.set()
        self.app.future.result(timeout=2)
        self.app.update_loop()
        self.assertEqual(self.app.expression.get(), "12*8")
        self.assertEqual(self.app.result_text.get(), "= 96")

    def test_clear_button_during_inference_reenables_recognition_after_worker_finishes(self):
        predictor = self._blocked_recognition()
        self.assertEqual(str(self.app.recognize_button["state"]), "disabled")
        self.app.clear_canvas()
        predictor.release.set()
        self.app.future.result(timeout=2)
        self.app.update_loop()
        self.assertEqual(str(self.app.recognize_button["state"]), "normal")


if __name__ == "__main__":
    unittest.main()
