"""Measure the headless camera pipeline and optional real-checkpoint inference.

Examples (run from the project directory)::

    python tools/benchmark.py --frames 600 --output docs/benchmark_synthetic.json
    python tools/benchmark.py --video ../reference.mp4 --frames 300
    python tools/benchmark.py --image writing.png --model models/air_math_cnn.pth

The timed pipeline includes mirror/fit, HSV tracking, stroke recording/raster,
camera overlay, canvas conversion, and PIL thumbnail preparation. It excludes
Tk PhotoImage creation/painting and real camera exposure/transport. Input reads
are timed separately. These are CPU throughput measurements, not camera FPS or
physical motion-to-screen latency. Synthetic frames are never an OCR accuracy
dataset, and a missing checkpoint is reported rather than replaced by a model.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.char_segmenter import segment_characters
from core.marker_tracker import MarkerTracker, StrokeRecorder
from core.math_recognizer import ExpressionPredictor, ModelUnavailableError


def latency_statistics(milliseconds: Iterable[float]) -> Dict[str, float]:
    values = np.asarray(list(milliseconds), dtype=np.float64)
    if values.size == 0:
        raise ValueError("No measured frames remain after warm-up.")
    return {
        "mean_ms": round(float(np.mean(values)), 4),
        "p50_ms": round(float(np.percentile(values, 50)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "max_ms": round(float(np.max(values)), 4),
    }


def synthetic_frame(index: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Create a moving, in-range blue marker and an oversized blue distractor."""
    frame = np.full((height, width, 3), (55, 60, 65), dtype=np.uint8)
    cv2.rectangle(frame, (5, 5), (110, 90), (255, 0, 0), -1)
    x = round(width * (0.5 + 0.28 * np.sin(index * 0.037)))
    y = round(height * (0.5 + 0.24 * np.sin(index * 0.071)))
    # 18 consecutive absent frames exercise the 0.35s pen-up path at 30Hz.
    if index % 150 < 132:
        cv2.circle(frame, (x, y), 12, (255, 0, 0), -1)
    return frame


def _fit_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(640 / width, 480 / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    output = np.zeros((480, 640, 3), np.uint8)
    hh, ww = resized.shape[:2]
    x, y = (640 - ww) // 2, (480 - hh) // 2
    output[y:y + hh, x:x + ww] = resized
    return output


def _prepare_thumbnail(bgr: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    image.thumbnail(size, Image.Resampling.LANCZOS)
    return image


def benchmark_tracking(
    video: Optional[Path] = None,
    frames: int = 300,
    warmup: int = 30,
    preview_size: Tuple[int, int] = (572, 420),
) -> Dict:
    if frames < 1 or warmup < 0:
        raise ValueError("Frames must be positive; warm-up must be nonnegative.")
    tracker, recorder = MarkerTracker(), StrokeRecorder()
    canvas = np.full((480, 640), 255, dtype=np.uint8)
    capture = None
    source_fps = 30.0
    if video is not None:
        video = Path(video).resolve()
        if not video.is_file():
            raise ValueError("Video file does not exist: {}".format(video))
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise ValueError("OpenCV cannot open this video: {}".format(video))
        measured_fps = capture.get(cv2.CAP_PROP_FPS)
        if measured_fps and measured_fps > 0:
            source_fps = float(measured_fps)
    input_latencies, pipeline_latencies, render_latencies, totals = [], [], [], []
    detections = 0
    processing_start = time.perf_counter()
    try:
        for index in range(frames + warmup):
            input_started = time.perf_counter()
            if capture is None:
                source = synthetic_frame(index)
            else:
                ok, source = capture.read()
                if not ok:
                    break
            input_ms = (time.perf_counter() - input_started) * 1000
            started = time.perf_counter()
            frame = _fit_frame(cv2.flip(source, 1))
            point = tracker.track(frame)
            # Recorded/synthetic time makes missing-marker pen-up independent
            # of how fast this offline benchmark happens to run on the CPU.
            line = recorder.update(point, now=index / source_fps)
            if line:
                a, b = line
                cv2.line(canvas, a, b, 20, 7, cv2.LINE_AA)
                if a == b:
                    cv2.circle(canvas, a, 4, 20, -1, cv2.LINE_AA)
            frame[canvas < 160] = (20, 225, 255)
            if point:
                cv2.circle(frame, point, 10, (50, 220, 100), 2, cv2.LINE_AA)
            canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            render_started = time.perf_counter()
            # Both display surfaces undergo the same color conversion and
            # LANCZOS thumbnail preparation as the desktop UI.
            _prepare_thumbnail(canvas_bgr, preview_size)
            _prepare_thumbnail(frame, preview_size)
            stopped = time.perf_counter()
            if index >= warmup:
                input_latencies.append(input_ms)
                pipeline_latencies.append((render_started - started) * 1000)
                render_latencies.append((stopped - render_started) * 1000)
                totals.append((stopped - started) * 1000)
                detections += int(point is not None)
    finally:
        if capture is not None:
            capture.release()
    wall_seconds = time.perf_counter() - processing_start
    if not totals:
        raise ValueError("Video ended before any measured frame; reduce --warmup.")
    total_cpu_ms = sum(totals)
    report = {
        "source": str(video) if video is not None else "synthetic moving blue marker",
        "measured_frames": len(totals),
        "warmup_frames": warmup,
        "processing_resolution": [640, 480],
        "thumbnail_bounds": list(preview_size),
        "marker_detected_frames": detections,
        "recorded_strokes": len(recorder.strokes),
        "tracker_stroke_canvas": latency_statistics(pipeline_latencies),
        "pil_display_preparation": latency_statistics(render_latencies),
        "headless_pipeline_total": latency_statistics(totals),
        "source_read_or_generation": latency_statistics(input_latencies),
        "processing_throughput_frames_per_second": round(len(totals) * 1000 / total_cpu_ms, 2),
        "benchmark_wall_seconds_including_warmup_and_reads": round(wall_seconds, 4),
        "headless_p95_below_30ms": bool(np.percentile(totals, 95) < 30),
        "scope": "CPU pipeline including PIL thumbnails; excludes Tk painting, camera exposure and transport. Throughput is not camera FPS.",
    }
    return report


def benchmark_recognition(image_path: Path, model_path: Path, runs: int = 30) -> Dict:
    if runs < 1:
        raise ValueError("Recognition runs must be positive.")
    image_path = Path(image_path).resolve()
    if not image_path.is_file():
        raise ValueError("Image file does not exist: {}".format(image_path))
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("OpenCV cannot decode the handwriting image.")
    started = time.perf_counter()
    segments = segment_characters(image)
    segmentation_ms = (time.perf_counter() - started) * 1000
    report = {
        "image": str(image_path),
        "model": str(Path(model_path).resolve()),
        "segmented_characters": len(segments),
        "boxes": [list(segment.box) for segment in segments],
        "single_segmentation_ms": round(segmentation_ms, 4),
        "scope": "Segmentation, CPU CNN, top-3 search and AST calculation. Excludes model loading and GUI painting. No accuracy claim without labelled inputs.",
    }
    try:
        predictor = ExpressionPredictor(model_path)
    except ModelUnavailableError as exc:
        report.update({"recognition_available": False, "reason": str(exc)})
        return report
    # Warm model caches once; no predictions are manufactured when absent.
    predictor.predict_and_solve(image)
    latencies = []
    result = None
    for _ in range(runs):
        started = time.perf_counter()
        result = predictor.predict_and_solve(image)
        latencies.append((time.perf_counter() - started) * 1000)
    report.update({
        "recognition_available": True,
        "measured_runs": runs,
        "recognition_latency": latency_statistics(latencies),
        "recognition_p95_below_50ms": bool(np.percentile(latencies, 95) < 50),
        "predictions": [asdict(prediction) for prediction in result.predictions],
        "calculated_result": result.result,
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, help="Benchmark recorded video instead of a synthetic marker")
    parser.add_argument("--frames", type=int, default=300, help="Measured tracking frames (default: 300)")
    parser.add_argument("--warmup", type=int, default=30, help="Untimed initial tracking frames (default: 30)")
    parser.add_argument("--image", type=Path, help="Also benchmark segmentation and recognition of a white-canvas PNG")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "air_math_cnn.pth")
    parser.add_argument("--recognition-runs", type=int, default=30)
    parser.add_argument("--output", type=Path, help="Write the same JSON report to this file")
    args = parser.parse_args()
    report = {
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pillow": pillow_version,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
    }
    try:
        report["tracking"] = benchmark_tracking(args.video, args.frames, args.warmup)
        if args.image:
            report["recognition"] = benchmark_recognition(args.image, args.model, args.recognition_runs)
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    # ASCII escaping keeps stdout usable in Windows legacy console encodings;
    # the optional JSON file retains Vietnamese path and diagnostic characters.
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
