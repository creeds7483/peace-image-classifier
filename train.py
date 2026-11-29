"""Train an Apple/Banana/Orange classifier from dataset.zip. Run: python train.py"""

import hashlib
import pickle
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

CLASSES = ["Apple", "Banana", "Orange"]

def preprocess_image(image):
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Use a readable colour image.")
    resized = cv2.resize(image, (64, 64), interpolation=cv2.INTER_LINEAR)
    return resized.reshape(-1).astype(np.float32) / np.float32(255.0)

def load_dataset(filename="dataset.zip"):
    if Path(filename).stat().st_size > 10_000_000:
        raise ValueError("Use a dataset ZIP smaller than 10 MB.")
    features, labels, seen = [], [], {}
    duplicates = 0
    with zipfile.ZipFile(filename) as archive:
        members = archive.infolist()
        if len(members) > 1000 or sum(item.file_size for item in members) > 20_000_000:
            raise ValueError("Use at most 1000 files and 20 MB of uncompressed data.")
        for item in sorted(members, key=lambda item: item.filename):
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if len(path.parts) != 3 or path.parts[0] != "dataset" or path.parts[1] not in CLASSES:
                raise ValueError("Put images inside dataset/Apple, dataset/Banana or dataset/Orange.")
            if item.file_size == 0 or item.file_size > 2_000_000 or "\\" in item.filename:
                raise ValueError("Image files must be nonempty, smaller than 2 MB, and use normal ZIP paths.")
            image = cv2.imdecode(np.frombuffer(archive.read(item), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[0] * image.shape[1] > 1_000_000:
                raise ValueError(f"Unreadable or oversized image: {item.filename}")
            vector = preprocess_image(image)
            label = path.parts[1]
            key = hashlib.sha256(vector.tobytes()).digest()
            if key in seen:
                if seen[key] != label:
                    raise ValueError("The same image has two labels. Correct its class folder.")
                duplicates += 1
                continue
            seen[key] = label
            features.append(vector)
            labels.append(label)
    counts = Counter(labels)
    if any(counts[label] < 5 for label in CLASSES):
        raise ValueError("Each class needs at least five different images; the supplied ZIP has 60.")
    X, y = np.stack(features), np.asarray(labels)
    if not np.isfinite(X).all():
        raise ValueError("Image features must contain only finite numbers.")
    return X, y, duplicates


def main():
    X, y, duplicates = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    if set(y_train) != set(CLASSES) or set(y_test) != set(CLASSES):
        raise ValueError("Add more images so every class appears in both groups.")
    model = SVC(kernel="linear")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=CLASSES)
    results = (
        f"Classes: {', '.join(CLASSES)}\n"
        f"Unique images: {len(y)}; duplicates excluded: {duplicates}\n"
        f"Training images: {len(y_train)}; test images: {len(y_test)}\n"
        f"Split: 80/20, stratified, seed 42\n"
        f"Test accuracy: {accuracy:.2%} ({sum(predictions == y_test)}/{len(y_test)})\n"
        f"Confusion matrix (rows actual, columns predicted):\n{matrix}\n"
        "This score uses public white-background images, not a webcam test.\n"
    )
    print(results)
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(cmap="Blues", colorbar=False)
    plt.title(f"Test accuracy: {accuracy:.2%}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)

    with open("model.pkl", "wb") as stream:
        pickle.dump(model, stream, protocol=4)
    Path("results.txt").write_text(results, encoding="utf-8")
    print("Saved model.pkl, results.txt and confusion_matrix.png.")
    plt.close("all")


if __name__ == "__main__":
    main()
