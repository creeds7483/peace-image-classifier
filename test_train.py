"""Temporary generated images here are test fixtures only, never training data."""

import ast
import json
import pickle
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from train import load_dataset, preprocess_image, split_indices, train_and_export
from predict import load_classifier
from zip_dataset import extract_dataset_zip


def write_fixture_image(path, value, compression=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((8, 12, 3), value, dtype=np.uint8)
    image[:, :, 1] = value + 1
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, compression])
    if not ok:
        raise AssertionError("Could not encode temporary test fixture")
    path.write_bytes(encoded.tobytes())


def create_fixture_dataset(root):
    for class_index, label in enumerate(("fixture_a", "fixture_b")):
        for i in range(5):
            write_fixture_image(root / label / f"{i}.png", 20 + class_index * 100 + i)


class TrainingTests(unittest.TestCase):
    def test_preprocessing_preserves_bgr_and_float32_scale(self):
        image = np.zeros((3, 5, 3), dtype=np.uint8)
        image[:] = [255, 128, 0]
        vector = preprocess_image(image)
        self.assertEqual(vector.shape, (12288,))
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_allclose(vector[:3], [1.0, np.float32(128) / 255, 0.0])
        with self.assertRaises(ValueError):
            preprocess_image(np.zeros((8, 8), dtype=np.uint8))

    def test_week3_notebook_preprocessing_matches_training(self):
        notebook_path = Path(__file__).with_name("Week3_Live_Webcam.ipynb")
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        functions = []
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and not source.lstrip().startswith("%"):
                functions.extend(node for node in ast.parse(source).body
                                 if isinstance(node, ast.FunctionDef) and node.name == "preprocess_image")
        self.assertEqual(len(functions), 1)
        namespace = {"np": np, "cv2": cv2}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "webcam_preprocessing", "exec"), namespace)
        rng = np.random.default_rng(42)
        for shape in ((8, 12, 3), (64, 64, 3), (91, 53, 3)):
            image = rng.integers(0, 256, size=shape, dtype=np.uint8)
            np.testing.assert_array_equal(preprocess_image(image), namespace["preprocess_image"](image))

    def test_duplicates_are_removed_before_reproducible_stratified_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_fixture_dataset(root)
            write_fixture_image(root / "fixture_a" / "duplicate.png", 20, compression=9)
            features, labels, records, duplicates = load_dataset(root)
            self.assertEqual(features.shape, (10, 12288))
            self.assertEqual(len(duplicates), 1)
            self.assertEqual(len({r["preprocessed_sha256"] for r in records}), 10)
            train, test = split_indices(labels)
            train_again, test_again = split_indices(labels)
            np.testing.assert_array_equal(train, train_again)
            np.testing.assert_array_equal(test, test_again)
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(labels[train]), {"fixture_a", "fixture_b"})
            self.assertEqual(set(labels[test]), {"fixture_a", "fixture_b"})
            self.assertEqual(len(test), 2)

    def test_conflicting_labels_and_corrupt_images_stop_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_fixture_dataset(root)
            conflict = root / "fixture_b" / "conflict.png"
            write_fixture_image(conflict, 20)
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                load_dataset(root)
            conflict.unlink()
            (root / "fixture_a" / "corrupt.png").write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError, "Cannot decode"):
                load_dataset(root)

    def test_plain_pickle_export_and_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            artifacts = root / "temporary_test_artifacts"
            create_fixture_dataset(dataset)
            metrics, metadata = train_and_export(dataset, artifacts)
            with (artifacts / "model_classifier.pkl").open("rb") as stream:
                model = pickle.load(stream)
            self.assertEqual(model.n_features_in_, 12288)
            self.assertEqual(metadata["classes"], model.classes_.tolist())
            self.assertEqual(metrics["train_count"] + metrics["test_count"], 10)
            manifest = json.loads((artifacts / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["test"]), 2)
            self.assertTrue((artifacts / "confusion_matrix.png").stat().st_size > 0)
            self.assertTrue((artifacts / "confusion_matrix.csv").is_file())
            checked_model = load_classifier(artifacts / "model_classifier.pkl", artifacts / "metadata.json")
            self.assertEqual(checked_model.classes_.tolist(), ["fixture_a", "fixture_b"])

    def test_safe_zip_extraction_accepts_wrapper_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "dataset.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("dataset/class_a/a.png", b"fixture bytes")
                archive.writestr("dataset/class_b/b.png", b"fixture bytes")
            extracted = extract_dataset_zip(archive_path, root / "safe")
            self.assertEqual(extracted.name, "dataset")
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.png", b"fixture bytes")
            with self.assertRaisesRegex(ValueError, "Unsafe path"):
                extract_dataset_zip(archive_path, root / "unsafe")
            self.assertFalse((root / "escape.png").exists())

    def test_safe_zip_rejects_symbolic_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "linked.zip"
            link = zipfile.ZipInfo("dataset/class_a/link.png")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(link, "../../outside.png")
            with self.assertRaisesRegex(ValueError, "Links and special files"):
                extract_dataset_zip(archive_path, root / "extracted")
            self.assertFalse((root / "extracted").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
