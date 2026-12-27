import os
import csv
import unittest

BASE_DIR = r"E:\Trocr"
PKG_DIR = os.path.join(BASE_DIR, "phase44a_training_package")
MANIFEST_DIR = os.path.join(PKG_DIR, "manifests")

class TestPhase44A(unittest.TestCase):

    def test_01_manifest_existence(self):
        train_csv = os.path.join(MANIFEST_DIR, "train_manifest.csv")
        val_csv = os.path.join(MANIFEST_DIR, "validation_manifest.csv")
        test_csv = os.path.join(MANIFEST_DIR, "test_manifest_locked.csv")
        self.assertTrue(os.path.exists(train_csv))
        self.assertTrue(os.path.exists(val_csv))
        self.assertTrue(os.path.exists(test_csv))

    def test_02_dataset_counts_and_images(self):
        train_csv = os.path.join(MANIFEST_DIR, "train_manifest.csv")
        val_csv = os.path.join(MANIFEST_DIR, "validation_manifest.csv")
        test_csv = os.path.join(MANIFEST_DIR, "test_manifest_locked.csv")

        with open(train_csv, "r", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))
        with open(val_csv, "r", encoding="utf-8") as f:
            val_rows = list(csv.DictReader(f))
        with open(test_csv, "r", encoding="utf-8") as f:
            test_rows = list(csv.DictReader(f))

        self.assertGreater(len(train_rows), 0)
        self.assertGreater(len(val_rows), 0)
        self.assertGreater(len(test_rows), 0)

        # Image existence test
        for r in val_rows:
            img_p = os.path.join(BASE_DIR, r["image_path"])
            self.assertTrue(os.path.exists(img_p))

    def test_03_train_test_leakage(self):
        train_csv = os.path.join(MANIFEST_DIR, "train_manifest.csv")
        test_csv = os.path.join(MANIFEST_DIR, "test_manifest_locked.csv")

        with open(train_csv, "r", encoding="utf-8") as f:
            train_paths = {r["image_path"] for r in csv.DictReader(f)}
        with open(test_csv, "r", encoding="utf-8") as f:
            test_paths = {r["image_path"] for r in csv.DictReader(f)}

        overlap = train_paths.intersection(test_paths)
        self.assertEqual(len(overlap), 0)

    def test_04_augmentation_policy(self):
        val_csv = os.path.join(MANIFEST_DIR, "validation_manifest.csv")
        test_csv = os.path.join(MANIFEST_DIR, "test_manifest_locked.csv")

        with open(val_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.assertEqual(r.get("augmentation"), "0")

        with open(test_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.assertEqual(r.get("augmentation"), "0")

    def test_05_colab_package_completeness(self):
        colab_dir = os.path.join(PKG_DIR, "package", "phase44_colab")
        required_files = ["train_trocr.py", "evaluate_trocr.py", "dataset_loader.py", "metrics.py", "error_analysis.py", "requirements.txt", "README.md"]
        for fn in required_files:
            self.assertTrue(os.path.exists(os.path.join(colab_dir, fn)))

if __name__ == "__main__":
    unittest.main()
