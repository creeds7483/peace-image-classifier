"""Predict one local image with the trusted SVC produced by train.py."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import sklearn
from sklearn.svm import SVC

from train import PREPROCESSING, preprocess_image, read_image


def load_classifier(model_path: Path, metadata_path: Path) -> SVC:
    if model_path.suffix.lower() != ".pkl" or metadata_path.suffix.lower() != ".json":
        raise ValueError("Use a .pkl model and a .json metadata file.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must contain a JSON object.")
    preprocessing = metadata.get("preprocessing")
    if not isinstance(preprocessing, dict) or any(
        preprocessing.get(key) != value for key, value in PREPROCESSING.items()
    ):
        raise ValueError("The metadata preprocessing does not match train.py.")
    classes = metadata.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(label, str) and label for label in classes)
        or classes != sorted(set(classes))
    ):
        raise ValueError("Metadata classes must be sorted, unique class names.")
    versions = metadata.get("library_versions")
    saved_version = versions.get("scikit_learn") if isinstance(versions, dict) else None
    if not isinstance(saved_version, str) or not saved_version:
        raise ValueError("Metadata must include library_versions.scikit_learn.")
    if saved_version != sklearn.__version__:
        raise ValueError(
            f"Model requires scikit-learn {saved_version}; installed version is "
            f"{sklearn.__version__}. Use the training environment or install that version."
        )

    model_bytes = model_path.read_bytes()
    saved_hash = metadata.get("model_sha256")
    if not isinstance(saved_hash, str) or saved_hash != hashlib.sha256(model_bytes).hexdigest():
        raise ValueError("The model hash does not match metadata. Use files from the same training run.")
    print("Load only pickle files you generated and trust.", file=sys.stderr)
    classifier = pickle.loads(model_bytes)
    if not isinstance(classifier, SVC):
        raise ValueError("The model must be the plain sklearn SVC produced by train.py.")
    if getattr(classifier, "n_features_in_", None) != 12288:
        raise ValueError("The model must expect exactly 12288 image features.")
    if getattr(classifier, "classes_", None) is None or classifier.classes_.tolist() != classes:
        raise ValueError("Metadata classes do not match the model classes.")
    return classifier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify one image using model_classifier.pkl and metadata.json."
    )
    parser.add_argument("--model", type=Path, default=Path("model_classifier.pkl"))
    parser.add_argument("--metadata", type=Path, default=Path("metadata.json"))
    parser.add_argument("--image", type=Path, required=True, help="Image to classify")
    args = parser.parse_args()
    try:
        classifier = load_classifier(args.model, args.metadata)
        image_bgr = read_image(args.image)
        features = preprocess_image(image_bgr)
        label = classifier.predict(features.reshape(1, -1))[0]
    except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(f"Prediction: {label}")


if __name__ == "__main__":
    main()

