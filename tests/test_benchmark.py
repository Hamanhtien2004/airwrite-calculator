"""Check benchmark scope and unavailable-model behavior, not CPU speed."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from tools.benchmark import benchmark_recognition, benchmark_tracking, latency_statistics


class BenchmarkTests(unittest.TestCase):
    def test_synthetic_workload_detects_marker_and_reports_rendering(self):
        report = benchmark_tracking(frames=8, warmup=2)
        self.assertEqual(report["measured_frames"], 8)
        self.assertEqual(report["marker_detected_frames"], 8)
        self.assertGreater(report["pil_display_preparation"]["p50_ms"], 0)
        self.assertGreater(report["headless_pipeline_total"]["p50_ms"], 0)
        self.assertIn("not camera FPS", report["scope"])

    def test_statistics_and_invalid_input(self):
        self.assertEqual(latency_statistics([1, 2, 3])["p50_ms"], 2)
        with self.assertRaises(ValueError):
            latency_statistics([])
        with self.assertRaises(ValueError):
            benchmark_tracking(frames=0)

    def test_missing_model_reports_unavailable_without_fake_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "minus.png"
            canvas = np.full((100, 150), 255, np.uint8)
            cv2.line(canvas, (30, 50), (110, 50), 0, 5)
            success, encoded = cv2.imencode(".png", canvas)
            self.assertTrue(success)
            path.write_bytes(encoded.tobytes())
            report = benchmark_recognition(path, Path(temporary) / "missing.pth", runs=1)
        self.assertFalse(report["recognition_available"])
        self.assertEqual(report["segmented_characters"], 1)
        self.assertNotIn("predictions", report)


if __name__ == "__main__":
    unittest.main()
