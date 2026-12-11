"""Verify held-out report denominators using tiny fixed logits, without training."""

import importlib.util
import unittest

from core.train_cnn import _evaluate


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is not installed")
class TrainingMetricTests(unittest.TestCase):
    def setUp(self):
        import torch

        # Identity treats each input as a ready-made 14-class logits vector.
        self.torch = torch
        self.model = torch.nn.Identity()
        self.device = torch.device("cpu")

    def _logits(self, predictions):
        logits = self.torch.full((len(predictions), 14), -3.0)
        for row, prediction in enumerate(predictions):
            logits[row, prediction] = 3.0
        return logits

    def test_class_imbalance_keeps_pooled_macro_and_group_denominators_distinct(self):
        torch = self.torch
        labels = torch.tensor([0] * 8 + [1, 10, 10, 11])
        logits = self._logits([0] * 7 + [1, 0, 0, 11, 11])
        report = _evaluate(self.model, [(logits, labels)], self.device)
        self.assertEqual(report["samples"], 12)
        self.assertAlmostEqual(report["accuracy"], 8 / 12, places=6)
        self.assertAlmostEqual(report["digit_accuracy"], 7 / 9, places=6)
        self.assertAlmostEqual(report["operator_accuracy"], 1 / 3, places=6)
        # Only four classes are present. Unobserved classes must not count as
        # zero-accuracy rows and dilute macro accuracy toward zero.
        self.assertAlmostEqual(report["macro_accuracy"], (7 / 8 + 0 + 0 + 1) / 4, places=6)
        self.assertEqual(report["per_class"]["0"]["total"], 8)
        self.assertEqual(report["per_class"]["0"]["correct"], 7)
        self.assertEqual(report["per_class"]["+"]["total"], 2)
        self.assertEqual(report["per_class"]["+"]["accuracy"], 0)
        self.assertEqual(report["per_class"]["9"]["total"], 0)
        self.assertIsNone(report["per_class"]["9"]["accuracy"])
        # Confusion matrix rows are true labels, columns predicted labels.
        matrix = report["confusion_matrix"]
        self.assertEqual(matrix[0][0], 7)
        self.assertEqual(matrix[0][1], 1)
        self.assertEqual(matrix[10][0], 1)
        self.assertEqual(matrix[10][11], 1)
        self.assertEqual(sum(map(sum, matrix)), report["samples"])
        self.assertFalse(self.model.training)

    def test_loss_is_weighted_by_samples_and_invariant_to_batch_partition(self):
        torch = self.torch
        # The last item is confidently wrong; averaging batch means would give
        # it half the weight rather than the correct one-third of the weight.
        labels = torch.tensor([0, 1, 2])
        logits = self._logits([0, 1, 3])
        whole = _evaluate(self.model, [(logits, labels)], self.device)
        split = _evaluate(self.model, [(logits[:2], labels[:2]), (logits[2:], labels[2:])], self.device)
        expected = float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum")) / 3
        self.assertAlmostEqual(whole["loss"], expected, places=6)
        self.assertAlmostEqual(split["loss"], expected, places=6)
        self.assertEqual(split["confusion_matrix"], whole["confusion_matrix"])
        self.assertEqual(split["samples"], 3)

    def test_missing_digit_or_operator_group_is_none_not_a_false_zero(self):
        torch = self.torch
        operators = _evaluate(self.model, [(self._logits([10, 11]), torch.tensor([10, 11]))], self.device)
        self.assertIsNone(operators["digit_accuracy"])
        self.assertEqual(operators["operator_accuracy"], 1)
        digits = _evaluate(self.model, [(self._logits([0, 1]), torch.tensor([0, 1]))], self.device)
        self.assertEqual(digits["digit_accuracy"], 1)
        self.assertIsNone(digits["operator_accuracy"])

    def test_empty_loader_has_no_invented_per_class_observations(self):
        report = _evaluate(self.model, [], self.device)
        self.assertEqual(report["samples"], 0)
        self.assertEqual(report["accuracy"], 0)
        self.assertEqual(report["macro_accuracy"], 0)
        self.assertEqual(report["loss"], 0)
        self.assertIsNone(report["digit_accuracy"])
        self.assertIsNone(report["operator_accuracy"])
        self.assertTrue(all(item["accuracy"] is None for item in report["per_class"].values()))
        self.assertEqual(sum(map(sum, report["confusion_matrix"])), 0)


if __name__ == "__main__":
    unittest.main()
