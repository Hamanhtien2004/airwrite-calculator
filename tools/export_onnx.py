"""Export the trained 14-class CNN and deterministic Python parity fixtures.

The browser loads this actual trained model using ONNX Runtime Web. No model
training takes place here. ONNX logits are checked against PyTorch on a fixed
batch before publishing; fixtures preserve raw canvases and Python CNN outputs.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.char_segmenter import normalize_character, segment_characters
from core.model import AirMathCNN, CLASSES
from core.math_recognizer import safe_eval_math
from tools.evaluate_examples import vector_canvas, compose_handwriting, load_fixed_samples, EXPRESSIONS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "air_math_cnn.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "web" / "models" / "air_math_cnn.onnx")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "web" / "tests" / "fixtures" / "python-parity.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("Unexpected checkpoint class order")
    model = AirMathCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(args.output), export_params=True,
                      opset_version=17, do_constant_folding=True, input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "characters"}, "logits": {0: "characters"}})
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.output), sess_options=options, providers=["CPUExecutionProvider"])
    samples, _, _ = load_fixed_samples(ROOT / "data", ROOT / "data" / "hasyv2", 42)
    fixtures = []
    all_errors = []
    for kind in ("vector", "composed_heldout"):
        for expression in EXPRESSIONS:
            canvas = vector_canvas(expression) if kind == "vector" else compose_handwriting(expression, samples)
            segments = segment_characters(canvas)
            batch = np.stack([segment.image for segment in segments]).astype(np.float32)[:, None] / 255
            with torch.inference_mode():
                expected_logits = model(torch.from_numpy(batch)).numpy()
            actual_logits = session.run(["logits"], {"images": batch})[0]
            error = float(np.max(np.abs(expected_logits - actual_logits)))
            all_errors.append(error)
            if not np.allclose(expected_logits, actual_logits, rtol=1e-4, atol=1e-4):
                raise ValueError("ONNX output differs from PyTorch: {}".format(error))
            expected_expression = "".join(CLASSES[index] for index in expected_logits.argmax(1))
            if expected_expression != expression:
                raise ValueError("Fixed fixture did not match training report: {}".format(expression))
            # PNG is compact and is decoded with the existing cv2/Pillow pipeline
            # by test tools; RLE keeps JS tests independent of image packages.
            runs = []
            for value in canvas.flat:
                value = int(value)
                if runs and runs[-1][0] == value:
                    runs[-1][1] += 1
                else:
                    runs.append([value, 1])
            fixtures.append({"kind": kind, "expression": expression, "result": safe_eval_math(expression),
                             "width": 640, "height": 480, "gray_rle": runs,
                             "segments": [{"box": list(segment.box), "image": base64.b64encode(segment.image.tobytes()).decode("ascii")}
                                          for segment in segments],
                             "pytorch_logits": expected_logits.tolist(), "onnx_max_abs_error": error})
    metadata = {
        "classes": list(CLASSES), "input_name": "images", "output_name": "logits", "input_shape": ["N", 1, 28, 28],
        "checkpoint_sha256": digest(args.checkpoint), "onnx_sha256": digest(args.output), "opset": 17,
        "source_test_accuracy": checkpoint["metadata"]["test"]["accuracy"],
        "source_test_scope": checkpoint["metadata"]["test_scope"],
        "max_logit_abs_error_vs_pytorch": max(all_errors),
        "note": "Desktop character accuracy is not a browser-camera expression accuracy measurement.",
    }
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    args.fixtures.parent.mkdir(parents=True, exist_ok=True)
    args.fixtures.write_text(json.dumps({"metadata": metadata, "cases": fixtures}, separators=(",", ":")), encoding="utf-8")
    print("ONNX model verified; max absolute logit error: {:.8g}".format(max(all_errors)))
    print("Exported model: {} bytes, 8 fixed full-pipeline parity fixtures.".format(args.output.stat().st_size))


if __name__ == "__main__":
    main()
