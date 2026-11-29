"""Train the workshop's linear SVM on real images in dataset/<class>/ folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

IMAGE_SIZE = (64, 64)
RANDOM_STATE = 42
TEST_SIZE = 0.20
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PREPROCESSING = {
    "width": 64,
    "height": 64,
    "channels": 3,
    "color_order": "BGR",
    "resize_interpolation": "INTER_LINEAR",
    "scaling": "float32 / 255.0",
    "flatten_order": "C",
    "n_features": 12288,
}


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Return exactly the features used by both training and webcam inference."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or min(image_bgr.shape[:2]) == 0
    ):
        raise ValueError("Expected a nonempty uint8 BGR image with three channels.")
    resized = cv2.resize(image_bgr, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    return resized.reshape(-1).astype(np.float32) / np.float32(255.0)


def read_image(path: Path) -> np.ndarray:
    """imdecode also supports Windows filenames containing non-ASCII characters."""
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image_bgr


def load_dataset(dataset_dir: str | Path):
    """Load sorted class folders; remove same-class duplicates before splitting.

    Different files producing identical 64x64 features count as duplicates.
    A duplicate assigned to different classes is an error, since its label is
    ambiguous. Unreadable supported image files are also errors.
    """
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset folder does not exist: {root}")
    class_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))),
        key=lambda p: p.name,
    )
    if len(class_dirs) < 2:
        raise ValueError("Create at least two class folders inside dataset/ and add real images.")
    features, labels, records, duplicates = [], [], [], []
    seen = {}
    for class_dir in class_dirs:
        paths = sorted(
            (p for p in class_dir.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
             and not any(part.startswith((".", "__")) for part in p.relative_to(class_dir).parts)),
            key=lambda p: p.as_posix(),
        )
        for path in paths:
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"An image points outside the dataset: {path}")
            raw = path.read_bytes()
            vector = preprocess_image(read_image(path))
            feature_hash = hashlib.sha256(vector.tobytes()).hexdigest()
            record = {
                "filename": path.relative_to(root).as_posix(),
                "label": class_dir.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "preprocessed_sha256": feature_hash,
            }
            if feature_hash in seen:
                kept = seen[feature_hash]
                if kept["label"] != record["label"]:
                    raise ValueError(
                        f"Duplicate image has conflicting labels: {kept['filename']} and "
                        f"{record['filename']}. Keep it in the correct class only."
                    )
                duplicates.append({**record, "kept_filename": kept["filename"],
                                   "reason": "identical preprocessed image"})
                continue
            seen[feature_hash] = record
            features.append(vector)
            labels.append(class_dir.name)
            records.append(record)
    counts = Counter(labels)
    too_small = {p.name: counts[p.name] for p in class_dirs if counts[p.name] < 2}
    if too_small:
        raise ValueError(
            f"Each class needs at least two different readable images after deduplication: {too_small}. "
            "Use many more images for a useful model."
        )
    return np.stack(features), np.asarray(labels), records, duplicates


def split_indices(labels: np.ndarray):
    """Keep the workshop's reproducible, stratified 80/20 split."""
    counts = Counter(labels.tolist())
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("Stratified splitting needs two classes and at least two images per class.")
    test_count = math.ceil(len(labels) * TEST_SIZE)
    if min(test_count, len(labels) - test_count) < len(counts):
        raise ValueError(
            f"{len(labels)} images cannot give every class a sample in an 80/20 split. "
            "Add more different images; start with at least five per class."
        )
    train_idx, test_idx = train_test_split(
        np.arange(len(labels)), test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
    )
    expected_classes = set(counts)
    if set(labels[train_idx]) != expected_classes or set(labels[test_idx]) != expected_classes:
        raise ValueError(
            "The 80/20 split left a class without a training or test example. "
            f"Add more images to the smaller classes. Current counts: {dict(counts)}"
        )
    return train_idx, test_idx


def export_artifacts(model, features, labels, records, duplicates, train_idx, test_idx,
                     output_dir: str | Path, dataset_dir: str | Path):
    """Write measured evaluation results, the model, and reproducibility records."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output = Path(output_dir).resolve()
    dataset_root = Path(dataset_dir).resolve()
    if output == dataset_root or output.is_relative_to(dataset_root):
        raise ValueError("Put the output folder outside dataset/ so it is not treated as a class.")
    output.mkdir(parents=True, exist_ok=True)
    classes = model.classes_.tolist()
    predicted = model.predict(features[test_idx])
    matrix = confusion_matrix(labels[test_idx], predicted, labels=classes)
    metrics = {
        "test_accuracy": float(accuracy_score(labels[test_idx], predicted)),
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
        "unique_image_count": int(len(labels)),
        "duplicate_image_count_excluded": len(duplicates),
        "class_counts": dict(sorted(Counter(labels.tolist()).items())),
        "test_class_counts": dict(sorted(Counter(labels[test_idx].tolist()).items())),
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            labels[test_idx], predicted, labels=classes, output_dict=True, zero_division=0
        ),
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratified": True},
    }
    model_path = output / "model_classifier.pkl"
    with model_path.open("wb") as stream:
        pickle.dump(model, stream, protocol=4)
    manifest = {
        "dataset_directory": str(dataset_root),
        "split": metrics["split"],
        "train": [records[int(i)] for i in train_idx],
        "test": [records[int(i)] for i in test_idx],
        "excluded_duplicates": duplicates,
    }
    dataset_signature = "\n".join(f"{r['filename']}\t{r['sha256']}" for r in records)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "sklearn.svm.SVC",
        "model_parameters": {"kernel": "linear"},
        "model_filename": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "preprocessing": PREPROCESSING,
        "classes": classes,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset_manifest_sha256": hashlib.sha256(dataset_signature.encode("utf-8")).hexdigest(),
        "split": metrics["split"],
        "evaluation": {"test_accuracy": metrics["test_accuracy"],
                       "train_count": metrics["train_count"], "test_count": metrics["test_count"]},
    }
    for name, payload in (("metrics.json", metrics), ("metadata.json", metadata),
                          ("split_manifest.json", manifest)):
        (output / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual / predicted", *classes])
        for label, row in zip(classes, matrix.tolist()):
            writer.writerow([label, *row])
    for split_name, indices in (("train", train_idx), ("test", test_idx)):
        with (output / f"{split_name}_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["filename", "label", "sha256", "preprocessed_sha256"])
            writer.writeheader()
            writer.writerows(records[int(i)] for i in indices)
    side = max(6, len(classes) * 0.9)
    fig, ax = plt.subplots(figsize=(side, side))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Held-out test images — accuracy {metrics['test_accuracy']:.1%}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return metrics, metadata


def train_and_export(dataset_dir: str | Path, output_dir: str | Path):
    features, labels, records, duplicates = load_dataset(dataset_dir)
    train_idx, test_idx = split_indices(labels)
    model = SVC(kernel="linear")
    model.fit(features[train_idx], labels[train_idx])
    return export_artifacts(model, features, labels, records, duplicates, train_idx,
                            test_idx, output_dir, dataset_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"),
                        help="Folder containing one subfolder per image class")
    parser.add_argument("--output", type=Path, default=Path("artifacts"),
                        help="Folder for measured results and the exported model")
    args = parser.parse_args()
    try:
        metrics, _ = train_and_export(args.dataset, args.output)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Training stopped: {error}\n")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Train/test images: {metrics['train_count']}/{metrics['test_count']}")
    print(f"Duplicates excluded: {metrics['duplicate_image_count_excluded']}")
    print(f"Saved model and measured results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
