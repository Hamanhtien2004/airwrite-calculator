"""Reproducible full-pipeline examples, independent of model selection.

Uses the first official EMNIST test index for each required digit and the first
operator in each class of the deterministic HASY held-out test split. Selection
never inspects model scores. Composited canvases test segmentation + CNN + AST;
they are not camera handwriting, writer-disjoint evaluation, or an accuracy set.
Fixed vector-stroke examples are reported separately as synthetic smoke tests.

Run after training finishes::

    python tools/evaluate_examples.py --output docs/example_predictions.json
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Dict, Sequence

import cv2
import numpy as np
import torch
from torchvision.datasets import EMNIST

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.char_segmenter import normalize_character, segment_characters
from core.math_recognizer import CLASSES, ExpressionPredictor, safe_eval_math
from core.train_cnn import _fingerprint, load_symbol_records, split_symbols


EXPRESSIONS = ("25+14", "12*8", "9-3", "8/2")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def tight_foreground(image):
    _, foreground = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(foreground)
    if points is None:
        raise ValueError("Selected source image is blank; selection is not replaced")
    x, y, w, h = cv2.boundingRect(points)
    return foreground[y:y + h, x:x + w]


def load_fixed_samples(data_dir: Path, symbols_dir: Path, seed: int):
    emnist = EMNIST(str(data_dir), split="digits", train=False, download=False)
    _, _, operator_test = split_symbols(load_symbol_records(symbols_dir), seed)
    samples, descriptors = {}, {}
    for character in sorted(set("".join(EXPRESSIONS))):
        if character.isdigit():
            label = int(character)
            matches = np.flatnonzero(emnist.targets.numpy() == label)
            if not len(matches):
                raise ValueError("No official test example for digit {}".format(character))
            index = int(matches[0])
            image = emnist.data[index].numpy().T.copy()
            descriptor = {
                "dataset": "EMNIST Digits, official test",
                "index": index,
                "orientation": "transpose raw tensor",
                "selection": "first index with this label in official test order",
            }
        else:
            label = CLASSES.index(character)
            record = next(record for record in operator_test if record.label == label)
            raw = cv2.imdecode(np.fromfile(str(record.path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError("Cannot read selected held-out image: {}".format(record.path))
            edges = np.concatenate((raw[0], raw[-1], raw[:, 0], raw[:, -1]))
            image = 255 - raw if np.median(edges) > 127 else raw
            descriptor = {
                "dataset": "HASYv2, held-out test split",
                "path": display_path(record.path),
                "sha256": record.digest,
                "selection": "first sample of this class in seeded test-split order",
            }
        samples[character] = tight_foreground(image)
        descriptors[character] = descriptor
    return samples, descriptors, _fingerprint(record.digest for record in operator_test)


def compose_handwriting(expression: str, samples: Dict[str, np.ndarray]):
    canvas = np.full((480, 640), 255, np.uint8)
    slot_width, maximum_dimension = 100, 80
    first_center = (640 - slot_width * (len(expression) - 1)) // 2
    for position, character in enumerate(expression):
        image = samples[character]
        height, width = image.shape
        scale = maximum_dimension / max(width, height)
        resized = cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
        h, w = resized.shape
        left, top = first_center + position * slot_width - w // 2, 240 - h // 2
        canvas[top:top + h, left:left + w] = 255 - resized
    return canvas


def vector_canvas(expression: str):
    """Fixed handwritten-like polylines; no fonts, no learned/sample selection."""
    strokes = {
        "1": [[(.25, .22), (.5, 0), (.5, 1)], [(.2, 1), (.8, 1)]],
        "2": [[(0, .2), (.2, .02), (.7, 0), (1, .2), (.95, .4), (0, 1), (1, 1)]],
        "3": [[(0, .05), (.7, 0), (1, .2), (.65, .48), (.3, .5),
               (.7, .5), (1, .7), (.85, .95), (.2, 1), (0, .9)]],
        "4": [[(.7, 0), (0, .65), (1, .65)], [(.7, 0), (.7, 1)]],
        "5": [[(1, 0), (.05, 0), (0, .5), (.7, .5), (1, .65), (.9, .9), (.6, 1), (0, .95)]],
        "8": [[(.5, 0), (.1, .05), (0, .25), (.25, .45), (.8, .55), (1, .75),
               (.85, .95), (.5, 1), (.1, .9), (0, .7), (.2, .5), (.8, .4), (1, .2), (.8, 0), (.5, 0)]],
        "9": [[(.9, .45), (.5, .55), (.1, .45), (0, .2), (.2, 0), (.7, 0),
               (1, .2), (.9, .65), (.5, 1)]],
        "+": [[(0, .5), (1, .5)], [(.5, .15), (.5, .85)]],
        "-": [[(0, .5), (1, .5)]],
        "*": [[(0, .15), (1, .85)], [(0, .85), (1, .15)]],
        "/": [[(.9, 0), (.1, 1)]],
    }
    canvas = np.full((480, 640), 255, np.uint8)
    first = (640 - 100 * (len(expression) - 1)) // 2
    for position, character in enumerate(expression):
        center = first + position * 100
        for stroke in strokes[character]:
            points = np.array([(round(center - 30 + x * 60), round(190 + y * 100)) for x, y in stroke], np.int32)
            cv2.polylines(canvas, [points], False, 20, 7, cv2.LINE_AA)
    return canvas


def classify_normalized(predictor, images: Sequence[np.ndarray]):
    batch = torch.from_numpy(np.stack(images).astype(np.float32)[:, None] / 255)
    with torch.inference_mode():
        probabilities = torch.softmax(predictor.model(batch), dim=1).cpu().numpy()
    return [
        {"prediction": CLASSES[int(row.argmax())], "score": float(row.max())}
        for row in probabilities
    ]


def latency_stats(values):
    return {
        "runs": len(values),
        "p50_ms": round(float(np.percentile(values, 50)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "max_ms": round(float(np.max(values)), 4),
    }


def evaluate_canvas(predictor, expression, canvas, runs):
    segments = segment_characters(canvas)
    segment_predictions = classify_normalized(predictor, [s.image for s in segments]) if segments else []
    predictor.predict_and_solve(canvas)  # untimed warm-up for this shape
    times = []
    response = None
    for _ in range(runs):
        started = time.perf_counter()
        response = predictor.predict_and_solve(canvas)
        times.append((time.perf_counter() - started) * 1000)
    prediction = response.predictions[0].expression if response.predictions else ""
    expected_result = safe_eval_math(expression)
    return {
        "expected_expression": expression,
        "expected_result": expected_result,
        "segmented_characters": len(segments),
        "expected_characters": len(expression),
        "segmentation_count_matches": len(segments) == len(expression),
        "segment_boxes_xywh": [list(s.box) for s in segments],
        "per_segment_classification": segment_predictions,
        "predictions": [asdict(p) for p in response.predictions],
        "recognized_expression": prediction,
        "expression_matches": prediction == expression,
        "calculated_result": response.result,
        "result_matches": response.result == expected_result,
        "latency_segmentation_cnn_beam_ast": latency_stats(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--symbols", type=Path, default=PROJECT_ROOT / "data" / "hasyv2")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "air_math_cnn.pth")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "example_predictions.json")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    checkpoint_digest = sha256(args.model)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    predictor = ExpressionPredictor(args.model)
    samples, descriptors, operator_fingerprint = load_fixed_samples(args.data_dir, args.symbols, args.seed)
    stored_fingerprint = checkpoint.get("metadata", {}).get("splits", {}).get("operator_test")
    if stored_fingerprint is not None and stored_fingerprint != operator_fingerprint:
        raise ValueError("HASY held-out split does not match the checkpoint's test fingerprint")
    direct_images = [normalize_character(samples[c]) for c in samples]
    direct_predictions = classify_normalized(predictor, direct_images)
    source_results = [
        {"expected": character, "source": descriptors[character], **prediction,
         "matches": prediction["prediction"] == character}
        for character, prediction in zip(samples, direct_predictions)
    ]
    report = {
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "opencv": cv2.__version__},
        "model_sha256": checkpoint_digest,
        "model_validation_epoch": checkpoint.get("metadata", {}).get("best_epoch"),
        "selection": "Fixed first official test digit index per class; first seeded held-out HASY test entry per operator. No prediction-based selection or retries.",
        "scope": "Four composed held-out handwriting examples and four vector smoke examples. Not an accuracy estimate, not camera handwriting, not writer-disjoint.",
        "confidence_scope": "Uncalibrated model softmax scores; expression score is a product of character scores.",
        "seed": args.seed,
        "operator_test_fingerprint": operator_fingerprint,
        "direct_source_symbol_classification": source_results,
        "composited_heldout_handwriting": [
            evaluate_canvas(predictor, expression, compose_handwriting(expression, samples), args.runs)
            for expression in EXPRESSIONS
        ],
        "synthetic_vector_smoke": [
            evaluate_canvas(predictor, expression, vector_canvas(expression), args.runs)
            for expression in EXPRESSIONS
        ],
    }
    if sha256(args.model) != checkpoint_digest:
        raise RuntimeError("Checkpoint changed during evaluation. Re-run after training completes.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
