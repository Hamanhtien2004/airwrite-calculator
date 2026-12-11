import itertools
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from core.math_recognizer import (
    CLASSES, ExpressionPredictor, ModelUnavailableError, beam_search_top3,
)


class BeamSearchTests(unittest.TestCase):
    def test_scores_match_exhaustive_sequences(self):
        # Check whole-sequence probabilities and deterministic tie ordering
        # against all possible paths, not an implementation-shaped expectation.
        rows = [[0.51, 0.49], [0.51, 0.49], [0.99, 0.01]]
        expected = sorted(
            (("".join("ab"[i] for i in indices), math.prod(rows[j][i] for j, i in enumerate(indices)))
             for indices in itertools.product(range(2), repeat=3)),
            key=lambda item: (-item[1], item[0]),
        )[:3]
        predictions = beam_search_top3(rows, classes=("a", "b"))
        self.assertEqual([p.expression for p in predictions], [s for s, _ in expected])
        for prediction, (_, score) in zip(predictions, expected):
            self.assertAlmostEqual(prediction.confidence, score)

    def test_only_top_two_classes_are_candidates(self):
        predictions = beam_search_top3([[0.5, 0.3, 0.2]], classes=("0", "1", "2"))
        self.assertEqual([p.expression for p in predictions], ["0", "1"])
        self.assertEqual(beam_search_top3([]), [])

    def test_sequence_ranking_uses_probability_ratios_not_absolute_gaps(self):
        # Position 2 has the smaller raw probability gap (.04 versus .05),
        # but changing position 1 gives the more likely complete expression.
        rows = [[.45, .4, .05, .05, .05], [.25, .21, .2, .18, .16]]
        predictions = beam_search_top3(rows, classes=("a", "b", "c", "d", "e"))
        self.assertEqual([p.expression for p in predictions], ["aa", "ba", "ab"])

    def test_zero_scores_and_bad_probabilities(self):
        self.assertEqual(beam_search_top3([[1, 0]], classes=("a", "b"))[0].expression, "a")
        for rows in ([[0, 0]], [[float("nan"), 0]], [[-1, 1]], [[1.1, 0]], [[0.5]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                beam_search_top3(rows, classes=("a", "b"))

    def test_actual_multichar_beam_is_sorted(self):
        rows = []
        for primary, alternative, score in (("2", "3", .95), ("5", "6", .8), ("+", "-", .9)):
            row = [0.0] * len(CLASSES)
            row[CLASSES.index(primary)] = score
            row[CLASSES.index(alternative)] = 1 - score
            rows.append(row)
        predictions = beam_search_top3(rows)
        self.assertEqual([p.expression for p in predictions], ["25+", "26+", "25-"])
        self.assertGreater(predictions[0].confidence, predictions[1].confidence)

    def test_missing_model_is_explicit_before_importing_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ModelUnavailableError):
                ExpressionPredictor(Path(directory) / "missing.pth")


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is not installed")
class CheckpointTests(unittest.TestCase):
    def test_rejects_mismatched_class_order_and_format(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pth"
            for metadata in (
                {"classes": list(reversed(CLASSES)), "state_dict": {}},
                {"classes": list(CLASSES), "format_version": 99, "state_dict": {}},
                {"state_dict": {}},
            ):
                with self.subTest(metadata=metadata):
                    torch.save(metadata, path)
                    with self.assertRaises(ModelUnavailableError):
                        ExpressionPredictor(path)

    def test_corrupt_checkpoint_gives_actionable_model_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.pth"
            path.write_bytes(b"This is not a trained tensor checkpoint.")
            with self.assertRaises(ModelUnavailableError):
                ExpressionPredictor(path)

    def test_metadata_checkpoint_loads_on_cpu_in_eval_mode(self):
        import torch
        from core.model import AirMathCNN

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pth"
            torch.save({
                "format_version": 1, "classes": list(CLASSES),
                "state_dict": AirMathCNN().state_dict(),
            }, path)
            predictor = ExpressionPredictor(path)
            self.assertFalse(predictor.model.training)
            self.assertEqual(next(predictor.model.parameters()).device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
