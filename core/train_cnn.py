"""Train/evaluate the 14-class CNN on EMNIST Digits and handwritten operators.

Run from the project directory: python -m core.train_cnn --help
No random weights, rendered fonts, or generated accuracy are used as a fallback.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


CLASSES = list("0123456789") + ["+", "-", "*", "/"]
OPERATOR_LABELS = {
    "+": 10, "plus": 10, "add": 10,
    "-": 11, "−": 11, "minus": 11, "subtract": 11,
    "*": 12, "×": 12, "x": 12, "X": 12, "\\times": 12,
    "times": 12, "multiply": 12,
    "/": 13, "÷": 13, ":": 13, "\\div": 13, "\\slash": 13,
    "divide": 13, "div": 13, "slash": 13,
}


@dataclass(frozen=True)
class SymbolRecord:
    path: Path
    label: int
    digest: str


def operator_label(value: str) -> Optional[int]:
    """Map supported HASY LaTeX symbols or folder names to the 14-class index."""
    return OPERATOR_LABELS.get(value.strip())


def _safe_image_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Dataset CSV contains a path outside its root") from exc
    if not path.is_file():
        raise FileNotFoundError("Missing operator image: {}".format(path))
    return path


def load_symbol_records(root: Path) -> List[SymbolRecord]:
    """Read extracted HASYv2, or root/{plus,minus,times,divide}/images.

    Exact duplicate image files are removed before splitting, including copies
    under different filenames. Conflicting labels for duplicate files fail fast.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("Operator dataset directory not found: {}".format(root))
    paths_and_labels = []
    csv_path = root / "hasy-data-labels.csv"
    if csv_path.is_file():
        symbol_names = {}
        symbols_csv = root / "symbols.csv"
        if symbols_csv.is_file():
            with symbols_csv.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    symbol_names[row.get("symbol_id", "")] = row.get("latex", "")
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                glyph = row.get("latex") or symbol_names.get(row.get("symbol_id", ""), "")
                label = operator_label(glyph)
                if label is not None:
                    relative = row.get("path", "")
                    if not relative:
                        raise ValueError("HASY CSV row lacks the path field")
                    paths_and_labels.append((_safe_image_path(root, relative), label))
    else:
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        for folder in sorted(root.iterdir()):
            label = operator_label(folder.name)
            if folder.is_dir() and label is not None:
                for path in sorted(folder.rglob("*")):
                    if path.is_file() and path.suffix.lower() in extensions:
                        paths_and_labels.append((path.resolve(), label))

    records = []
    seen = {}
    for path, label in paths_and_labels:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest] != label:
                raise ValueError("Identical operator image has conflicting labels: {}".format(path))
            continue
        seen[digest] = label
        records.append(SymbolRecord(path, label, digest))
    counts = {label: sum(r.label == label for r in records) for label in range(10, 14)}
    missing = [CLASSES[label] for label, count in counts.items() if count < 3]
    if missing:
        raise ValueError(
            "Each operator needs at least 3 distinct handwritten images for disjoint "
            "train/validation/test splits. Insufficient: {}. Use extracted HASYv2 "
            "or plus/minus/times/divide folders.".format(", ".join(missing))
        )
    return records


def split_symbols(records: Sequence[SymbolRecord], seed: int = 42):
    """Deterministic class-stratified 70/15/15 split with no duplicate images."""
    splits = ([], [], [])
    seen = set()
    for record in records:
        if record.digest in seen:
            raise ValueError("Deduplicate operator images before splitting")
        seen.add(record.digest)
    for label in range(10, 14):
        group = sorted((r for r in records if r.label == label), key=lambda r: r.digest)
        if len(group) < 3:
            raise ValueError("Every operator requires at least 3 distinct samples")
        random.Random(seed + label).shuffle(group)
        n_val = max(1, int(len(group) * 0.15))
        n_test = max(1, int(len(group) * 0.15))
        splits[0].extend(group[n_val + n_test:])
        splits[1].extend(group[:n_val])
        splits[2].extend(group[n_val:n_val + n_test])
    return splits


def split_digits(targets, seed: int = 42, max_train_per_class: int = 6000):
    """Hold validation out of EMNIST train; official EMNIST test stays separate."""
    train, validation = [], []
    values = targets.tolist() if hasattr(targets, "tolist") else list(targets)
    for label in range(10):
        indices = [i for i, value in enumerate(values) if int(value) == label]
        random.Random(seed + label).shuffle(indices)
        if len(indices) < 2:
            raise ValueError("EMNIST training data is missing digit {}".format(label))
        n_val = max(1, int(len(indices) * 0.1))
        validation.extend(indices[:n_val])
        candidates = indices[n_val:]
        train.extend(candidates[:max_train_per_class] if max_train_per_class else candidates)
    return train, validation


def _fingerprint(items) -> str:
    payload = "\n".join(sorted(str(item) for item in items)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class MathDataset:
    """Torch-compatible dataset; framework imports remain lazy for data inspection."""

    def __init__(self, emnist, digit_indices, symbols, augment=False, seed=42):
        self.emnist = emnist
        self.digit_indices = list(digit_indices)
        self.symbols = list(symbols)
        self.augment = augment
        self.seed = seed
        self.labels = [int(emnist.targets[i]) for i in self.digit_indices]
        self.labels.extend(record.label for record in self.symbols)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        import cv2
        import numpy as np
        import torch
        from .char_segmenter import normalize_character

        if index < len(self.digit_indices):
            # Raw EMNIST tensors are transposed relative to normal writing.
            image = self.emnist.data[self.digit_indices[index]].numpy().T.copy()
        else:
            record = self.symbols[index - len(self.digit_indices)]
            # imdecode+fromfile supports Unicode Windows dataset paths.
            raw = cv2.imdecode(np.fromfile(str(record.path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError("Unreadable operator image: {}".format(record.path))
            # HASY is dark ink on white. Accept custom inverse images as well.
            edges = np.concatenate((raw[0], raw[-1], raw[:, 0], raw[:, -1]))
            image = 255 - raw if np.median(edges) > 127 else raw

        _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if self.augment:
            # Pad before rotation so diagonal strokes cannot be clipped.
            image = cv2.copyMakeBorder(image, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
            height, width = image.shape
            rotation = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), random.uniform(-15, 15), 1.0)
            image = cv2.warpAffine(image, rotation, (width, height), borderValue=0)
            morph = random.choice(("none", "none", "dilate", "erode"))
            kernel = np.ones((2, 2), dtype=np.uint8)
            altered = (cv2.dilate(image, kernel) if morph == "dilate" else
                       cv2.erode(image, kernel) if morph == "erode" else image)
            # Thin minus/slash examples must survive augmentation.
            if np.count_nonzero(altered) >= 3:
                image = altered
        points = cv2.findNonZero(image)
        if points is None:
            raise ValueError("Blank image in training dataset at index {}".format(index))
        x, y, w, h = cv2.boundingRect(points)
        normalized = normalize_character(image[y:y + h, x:x + w])
        tensor = torch.from_numpy(normalized.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, self.labels[index]


def _evaluate(model, loader, device):
    import torch
    confusion = torch.zeros(14, 14, dtype=torch.int64)
    loss_sum, count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
            predictions = logits.argmax(1)
            encoded = labels.cpu() * 14 + predictions.cpu()
            confusion += torch.bincount(encoded, minlength=196).reshape(14, 14)
            count += len(labels)
    totals = confusion.sum(1)
    per_class = {
        symbol: {"correct": int(confusion[i, i]), "total": int(totals[i]),
                 "accuracy": float(confusion[i, i] / totals[i]) if totals[i] else None}
        for i, symbol in enumerate(CLASSES)
    }
    present_accuracies = [item["accuracy"] for item in per_class.values() if item["accuracy"] is not None]
    digit_count, operator_count = int(totals[:10].sum()), int(totals[10:].sum())
    return {"accuracy": float(confusion.diag().sum() / count) if count else 0.0,
            "macro_accuracy": sum(present_accuracies) / max(len(present_accuracies), 1),
            "digit_accuracy": float(confusion.diag()[:10].sum() / digit_count) if digit_count else None,
            "operator_accuracy": float(confusion.diag()[10:].sum() / operator_count) if operator_count else None,
            "loss": loss_sum / max(count, 1), "samples": count,
            "per_class": per_class, "confusion_matrix": confusion.tolist()}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", type=Path, required=True, help="Extracted HASYv2 or operator folders")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--download-emnist", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("models/air_math_cnn.pth"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-train-per-class", type=int, default=6000,
                        help="Maximum EMNIST training examples per digit; 0 uses all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="0 avoids Windows multiprocessing overhead")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="Evaluate a trusted local checkpoint only")
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT", help="Continue training model weights using new optimizer state")
    parser.add_argument("--target-accuracy", type=float, default=0.985)
    parser.add_argument("--require-target", action="store_true", help="Exit 2 if held-out accuracy misses target")
    parser.add_argument("--validation-stop", type=float, default=0.99,
                        help="Stop after consecutive validation epochs reaching this accuracy; 0 disables")
    parser.add_argument("--validation-stop-patience", type=int, default=2)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.max_train_per_class < 0 or args.threads < 1:
        raise SystemExit("epochs, batch size and threads must be positive; sample limit must be >= 0")
    if not (0 < args.target_accuracy <= 1):
        raise SystemExit("target accuracy must be in (0, 1]")
    if not (0 <= args.validation_stop <= 1) or args.validation_stop_patience < 1:
        raise SystemExit("validation stop must be in [0, 1] and patience must be positive")
    # Load data descriptors before importing torch so missing symbols produce a useful error.
    records = load_symbol_records(args.symbols)
    symbol_train, symbol_val, symbol_test = split_symbols(records, args.seed)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from torchvision.datasets import EMNIST
    from .model import AirMathCNN

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; use --device cpu")
    device = torch.device(args.device)
    emnist_train = EMNIST(str(args.data_dir), split="digits", train=True, download=args.download_emnist)
    emnist_test = EMNIST(str(args.data_dir), split="digits", train=False, download=args.download_emnist)
    digit_train, digit_val = split_digits(emnist_train.targets, args.seed, args.max_train_per_class)
    train_data = MathDataset(emnist_train, digit_train, symbol_train, augment=True, seed=args.seed)
    val_data = MathDataset(emnist_train, digit_val, symbol_val)
    test_data = MathDataset(emnist_test, range(len(emnist_test)), symbol_test)
    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers}
    val_loader = DataLoader(val_data, **loader_options)
    test_loader = DataLoader(test_data, **loader_options)
    model = AirMathCNN().to(device)
    split_ids = {
        "digit_train": _fingerprint(digit_train), "digit_validation": _fingerprint(digit_val),
        "operator_train": _fingerprint(r.digest for r in symbol_train),
        "operator_validation": _fingerprint(r.digest for r in symbol_val),
        "operator_test": _fingerprint(r.digest for r in symbol_test),
    }
    metadata = {
        "architecture": "AirMathCNN", "seed": args.seed,
        "datasets": {"digits": "EMNIST Digits, official train/test",
                     "operators": "HASYv2" if (args.symbols / "hasy-data-labels.csv").exists() else "custom handwritten operators"},
        "normalization": "foreground uint8, tight crop, shared normalize_character, /255",
        "emnist_orientation": "transpose raw 28x28 array",
        "splits": split_ids,
        "sample_counts": {"train": len(train_data), "validation": len(val_data), "test": len(test_data)},
        "operator_split_counts": {"train": len(symbol_train), "validation": len(symbol_val), "test": len(symbol_test)},
        "class_counts": {symbol: train_data.labels.count(i) for i, symbol in enumerate(CLASSES)},
        "test_scope": "Official EMNIST test plus sample-disjoint held-out handwritten operators; not writer-disjoint",
        "target_accuracy": args.target_accuracy,
    }
    provenance_file = args.data_dir / "download_provenance.json"
    if provenance_file.exists():
        metadata["download_provenance"] = json.loads(provenance_file.read_text(encoding="utf-8"))
    if args.resume and args.evaluate:
        raise ValueError("Use either --resume or --evaluate")
    if args.resume:
        previous = torch.load(str(args.resume), map_location="cpu", weights_only=True)
        if previous.get("classes") != CLASSES:
            raise ValueError("Resume checkpoint class order does not match the model")
        model.load_state_dict(previous["state_dict"])
        prior_metadata = previous.get("metadata", {})
        # Keep validation/test partitions stable even if training size increases.
        stable_partitions = ("digit_validation", "operator_train", "operator_validation", "operator_test")
        if any(prior_metadata.get("splits", {}).get(key) != split_ids[key] for key in stable_partitions):
            raise ValueError("Resume must use the original validation/test partitions")
        metadata["previous_training"] = prior_metadata
        metadata["resumed_from"] = str(args.resume)
        metadata["optimizer_restarted"] = True
    if args.evaluate:
        # Torch 2.1.2 supports weights_only; restrict loading to tensors/primitives.
        checkpoint = torch.load(str(args.evaluate), map_location="cpu", weights_only=True)
        if checkpoint.get("classes") != CLASSES:
            raise ValueError("Checkpoint class order does not match the 14-class model")
        previous = checkpoint.get("metadata", {}).get("splits")
        if previous is not None and previous != split_ids:
            raise ValueError("Evaluation dataset/split differs from checkpoint; use original symbols, seed and sample limit")
        model.load_state_dict(checkpoint["state_dict"])
        report = _evaluate(model, test_loader, device)
        report.update({"target_met": report["accuracy"] >= args.target_accuracy, "metadata": metadata})
        report_path = args.evaluate.with_suffix(".evaluation.json")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2 if args.require_target and not report["target_met"] else 0

    # Balance operators against EMNIST without copying test/validation examples.
    counts = np.bincount(train_data.labels, minlength=14)
    weights = torch.tensor([1.0 / counts[label] for label in train_data.labels], dtype=torch.double)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_data), replacement=True, generator=generator)
    train_loader = DataLoader(train_data, sampler=sampler, **loader_options)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    if args.resume:
        initial_validation = _evaluate(model, val_loader, device)
        best_accuracy = initial_validation["accuracy"]
        metadata.update({"best_epoch": 0, "validation": initial_validation})
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "metadata": metadata}, str(args.output))
        print("Resumed validation: {:.2%}".format(best_accuracy), flush=True)
    validation_streak = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        validation = _evaluate(model, val_loader, device)
        scheduler.step(validation["loss"])
        print("Epoch {}/{}: train loss {:.4f}; validation {:.2%}".format(
            epoch, args.epochs, loss_sum / max(count, 1), validation["accuracy"]), flush=True)
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            metadata.update({"best_epoch": epoch, "validation": validation})
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "metadata": metadata}, str(args.output))
        validation_streak = (validation_streak + 1 if args.validation_stop and
                             validation["accuracy"] >= args.validation_stop else 0)
        if validation_streak >= args.validation_stop_patience:
            print("Validation stopping criterion met for {} epochs; evaluating best checkpoint.".format(validation_streak), flush=True)
            break

    # Test once, using the best validation checkpoint; test never selects epochs.
    checkpoint = torch.load(str(args.output), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    report = _evaluate(model, test_loader, device)
    report["target_met"] = report["accuracy"] >= args.target_accuracy
    checkpoint["metadata"]["test"] = report
    torch.save(checkpoint, str(args.output))
    report_path = args.output.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(checkpoint["metadata"], indent=2, ensure_ascii=False), encoding="utf-8")
    print("Held-out test: {:.2%}; target {:.2%}: {}".format(
        report["accuracy"], args.target_accuracy, "MET" if report["target_met"] else "NOT MET"))
    print("Per-class counts, confusion matrix and data fingerprints: {}".format(report_path))
    return 2 if args.require_target and not report["target_met"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
