"""Data hygiene tests do not need torch, downloaded datasets, or a webcam."""
import csv
import tempfile
import unittest
from pathlib import Path

from core.train_cnn import (
    SymbolRecord, load_symbol_records, operator_label, split_digits, split_symbols,
)


class TrainingDataTests(unittest.TestCase):
    def test_hasy_operator_mapping(self):
        for value in ("+", "plus"):
            self.assertEqual(operator_label(value), 10)
        for value in ("-", "−", "minus"):
            self.assertEqual(operator_label(value), 11)
        for value in ("\\times", "×", "times"):
            self.assertEqual(operator_label(value), 12)
        for value in ("\\div", "÷", "/", "divide"):
            self.assertEqual(operator_label(value), 13)
        self.assertIsNone(operator_label("\\alpha"))
        self.assertIsNone(operator_label("\\frac"))

    def test_symbol_splits_are_stratified_disjoint_and_reproducible(self):
        records = [SymbolRecord(Path("{}.png".format(i)), label, "{}-{}".format(label, i))
                   for label in range(10, 14) for i in range(20)]
        first = split_symbols(records, seed=17)
        self.assertEqual(first, split_symbols(list(reversed(records)), seed=17))
        sets = [set(r.digest for r in group) for group in first]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(set.union(*sets), {r.digest for r in records})
        for split in first:
            self.assertEqual({r.label for r in split}, {10, 11, 12, 13})

    def test_reject_duplicate_records_before_split(self):
        records = [SymbolRecord(Path(str(i)), label, "{}-{}".format(label, i))
                   for label in range(10, 14) for i in range(3)]
        with self.assertRaises(ValueError):
            split_symbols(records + [records[0]])

    def test_hasy_csv_ignores_unrelated_symbols_and_removes_copies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for label, glyph in enumerate(("+", "-", "\\times", "\\div")):
                for i in range(4):
                    relative = "{}-{}.png".format(label, i)
                    (root / relative).write_bytes("unique {} {}".format(label, i).encode())
                    rows.append({"path": relative, "latex": glyph})
            (root / "copy.png").write_bytes((root / "0-0.png").read_bytes())
            rows.extend([{"path": "copy.png", "latex": "+"}, {"path": "does-not-exist.png", "latex": "\\alpha"}])
            with (root / "hasy-data-labels.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("path", "latex"))
                writer.writeheader()
                writer.writerows(rows)
            records = load_symbol_records(root)
            self.assertEqual(len(records), 16)
            self.assertEqual({r.label for r in records}, {10, 11, 12, 13})

    def test_missing_operator_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Each operator"):
                load_symbol_records(Path(temporary))

    def test_hasy_csv_cannot_escape_dataset_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            (Path(temporary) / "outside.png").write_bytes(b"outside")
            (root / "hasy-data-labels.csv").write_text("path,latex\n../outside.png,+\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside its root"):
                load_symbol_records(root)

    def test_duplicate_image_cannot_have_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "same.png").write_bytes(b"same image")
            (root / "hasy-data-labels.csv").write_text(
                "path,latex\nsame.png,+\nsame.png,-\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                load_symbol_records(root)

    def test_digit_validation_does_not_leak_into_training(self):
        targets = [label for label in range(10) for _ in range(20)]
        train, validation = split_digits(targets, seed=9, max_train_per_class=5)
        self.assertEqual(len(train), 50)
        self.assertEqual(len(validation), 20)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual((train, validation), split_digits(targets, 9, 5))
        larger_train, larger_validation = split_digits(targets, 9, 15)
        self.assertTrue(set(train) <= set(larger_train))
        self.assertEqual(validation, larger_validation)


if __name__ == "__main__":
    unittest.main()
