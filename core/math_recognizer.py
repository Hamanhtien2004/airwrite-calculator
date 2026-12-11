"""Recognition, exact top-three sequence search, and a restricted AST calculator.

Importing this module does not require PyTorch: the calculator and beam search
can be tested independently. A predictor only becomes usable after a compatible
trained checkpoint is loaded. Missing weights never produce random predictions.
"""

import ast
from dataclasses import dataclass, field
import math
import operator
from pathlib import Path
import pickle
import re
import time
from typing import Iterable, List, Sequence, Tuple, Union


CLASSES = tuple("0123456789") + ("+", "-", "*", "/")
MAX_EXPRESSION_LENGTH = 128
MAX_AST_DEPTH = 32
MAX_ABSOLUTE_VALUE = 1e100
MAX_SEGMENTS = 64

_NORMALIZATION = str.maketrans({
    "×": "*", "x": "*", "X": "*", "÷": "/", ":": "/",
    "−": "-", "–": "-", "﹣": "-", "＋": "+", "／": "/",
})
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPERATORS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def normalize_expression(expression: str) -> str:
    """Normalize visual operator variants without admitting Python identifiers."""
    if not isinstance(expression, str):
        raise ValueError("Expression must be text")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long")
    return re.sub(r"\s+", "", expression.translate(_NORMALIZATION))


def _checked_number(value: Union[int, float]) -> Union[int, float]:
    # bool is a subclass of int, so an exact type check is deliberate.
    if type(value) not in (int, float):
        raise ValueError("Only real numbers are supported")
    if abs(value) > MAX_ABSOLUTE_VALUE or not math.isfinite(value):
        raise ValueError("Number exceeds the supported range")
    return value


def _evaluate_node(node: ast.AST, depth: int = 0) -> Union[int, float]:
    if depth > MAX_AST_DEPTH:
        raise ValueError("Expression is too complex")
    if isinstance(node, ast.Constant):
        return _checked_number(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left, depth + 1)
        right = _evaluate_node(node.right, depth + 1)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return _checked_number(_BINARY_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _checked_number(
            _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand, depth + 1))
        )
    raise ValueError("Unsupported syntax")


def safe_eval_math(expression: str) -> str:
    """Return a display result for numbers and +, -, *, / only.

    Parentheses, unary signs, and decimal numbers are accepted by the calculator.
    The image classifier itself recognizes the 14 classes in ``CLASSES`` only.
    No Python code is evaluated, no attributes or calls are traversed, and
    bounded input size/depth/value keep malformed recognition output inexpensive.
    """
    try:
        cleaned = normalize_expression(expression)
        if not cleaned:
            return "Empty"
        if re.fullmatch(r"[0-9+\-*/().]+", cleaned) is None:
            return "Invalid Expression"
        result = _evaluate_node(ast.parse(cleaned, mode="eval").body)
        if isinstance(result, int):
            return str(result)
        if result == 0:
            return "0"
        if result.is_integer():
            return str(int(result))
        # Twelve significant digits retain useful fractions without exposing
        # binary float artifacts such as 0.30000000000000004.
        return format(result, ".12g")
    except ZeroDivisionError:
        return "Error: Div by 0"
    except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError):
        return "Invalid Expression"


@dataclass(frozen=True)
class Prediction:
    expression: str
    # Product of independent per-character softmax scores, NOT a calibrated
    # probability that the entire expression is correct.
    confidence: float


@dataclass
class RecognitionResult:
    predictions: List[Prediction] = field(default_factory=list)
    result: str = "Empty"
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    inference_ms: float = 0.0


class ModelUnavailableError(RuntimeError):
    """A compatible, trained CNN checkpoint could not be loaded."""


def beam_search_top3(
    probabilities: Iterable[Sequence[float]],
    classes: Sequence[str] = CLASSES,
) -> List[Prediction]:
    """Get the exact top 3 paths among each character's two best classes.

    Scores accumulate in log space. Keeping three prefixes at each position
    preserves the three best complete paths because all prefixes share the same
    suffix candidates. Syntax is deliberately not used to hide OCR mistakes.
    """
    beams = [("", 0.0)]
    count = 0
    for row in probabilities:
        count += 1
        if count > MAX_SEGMENTS:
            raise ValueError("Too many characters; clear the canvas and write a shorter expression")
        if len(row) != len(classes):
            raise ValueError("Class count does not match probability vector")
        values = [float(value) for value in row]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            raise ValueError("Invalid character probabilities")
        best = sorted(range(len(values)), key=lambda i: (-values[i], i))[:2]
        candidates = [
            (prefix + classes[index], score + math.log(values[index]))
            for prefix, score in beams
            for index in best if values[index] > 0
        ]
        beams = sorted(candidates, key=lambda item: (-item[1], item[0]))[:3]
        if not beams:
            raise ValueError("Each character needs a positive class probability")
    if count == 0:
        return []
    return [Prediction(expression, math.exp(score)) for expression, score in beams]


class ExpressionPredictor:
    def __init__(
        self,
        model_path: Union[str, Path] = Path(__file__).resolve().parents[1] / "models" / "air_math_cnn.pth",
        num_threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise ModelUnavailableError(
                "Chưa có mô hình CNN đã huấn luyện. Hãy chạy core.train_cnn để tạo "
                "models/air_math_cnn.pth; bảng vẽ và bộ tính toán vẫn sử dụng được."
            )
        try:
            import torch
            from .model import AirMathCNN

            self._torch = torch
            torch.set_num_threads(max(1, int(num_threads)))
            self.model = AirMathCNN(num_classes=len(CLASSES)).to("cpu")
            # Only tensor/primitive checkpoints are accepted; a .pth file must
            # not be permitted to execute arbitrary pickle code.
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict):
                raise ValueError("Checkpoint must be a dictionary")
            if "state_dict" in checkpoint:
                if tuple(checkpoint.get("classes", ())) != CLASSES:
                    raise ValueError("Checkpoint has missing or incompatible class metadata")
                if checkpoint.get("format_version", 1) != 1:
                    raise ValueError("Unsupported checkpoint format")
                state_dict = checkpoint["state_dict"]
            else:
                # Legacy plain state_dict files follow the documented class
                # order; newly trained files always include explicit metadata.
                state_dict = checkpoint
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()
        except (ImportError, RuntimeError, ValueError, TypeError, KeyError, OSError, EOFError, pickle.UnpicklingError) as exc:
            raise ModelUnavailableError(
                "Không thể nạp mô hình CNN tương thích: {}".format(exc)
            ) from exc

    def predict_and_solve(self, canvas_gray) -> RecognitionResult:
        from .char_segmenter import segment_characters

        started = time.perf_counter()
        segments = segment_characters(canvas_gray)
        if not segments:
            return RecognitionResult(inference_ms=(time.perf_counter() - started) * 1000)
        if len(segments) > MAX_SEGMENTS:
            raise ValueError("Too many characters; clear the canvas and write a shorter expression")
        import numpy as np

        torch = self._torch
        images = np.stack([segment.image for segment in segments]).astype(np.float32) / 255.0
        batch = torch.from_numpy(images[:, None, :, :])
        with torch.inference_mode():
            logits = self.model(batch)
            probabilities = torch.softmax(logits, dim=1).cpu().tolist()
        predictions = beam_search_top3(probabilities)
        return RecognitionResult(
            predictions=predictions,
            result=safe_eval_math(predictions[0].expression),
            boxes=[tuple(segment.box) for segment in segments],
            inference_ms=(time.perf_counter() - started) * 1000,
        )
