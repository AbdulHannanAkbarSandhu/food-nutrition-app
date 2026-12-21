import tempfile
import unittest
from pathlib import Path

from audit_yolo_dataset import audit_dataset
from train_detector import validate_dataset


class YoloAuditTests(unittest.TestCase):
    def test_detects_missing_orphan_and_malformed_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "train" / "images"
            label_dir = root / "train" / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "good.jpg").write_bytes(b"image")
            (image_dir / "missing.jpg").write_bytes(b"image")
            (label_dir / "good.txt").write_text("0 0.5 0.5 0.25 0.25\ninvalid\n")
            (label_dir / "orphan.txt").write_text("1 0.5 0.5 0.1 0.1\n")
            report = audit_dataset(root)

        self.assertEqual(report["missing_labels"], ["train/missing"])
        self.assertEqual(report["orphan_labels"], ["train/orphan"])
        self.assertEqual(report["malformed_labels"], ["train/good.txt:2"])
        self.assertEqual(report["class_counts"], {"0": 1, "1": 1})

    def test_accepts_segmentation_polygon_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "train" / "images"
            label_dir = root / "train" / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "polygon.jpg").write_bytes(b"image")
            (label_dir / "polygon.txt").write_text("2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
            report = audit_dataset(root)

        self.assertFalse(report["malformed_labels"])
        self.assertEqual(report["class_counts"], {"2": 1})

    def test_accepts_valid_empty_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "valid", "test"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
            report = audit_dataset(root)

        self.assertEqual(report["total_images"], 0)
        self.assertFalse(report["malformed_labels"])

    def test_training_validation_rejects_missing_split_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train" / "images").mkdir(parents=True)
            (root / "train" / "labels").mkdir(parents=True)
            with self.assertRaises(ValueError):
                validate_dataset(root)


if __name__ == "__main__":
    unittest.main()
