import os
import csv
import sys
import hashlib
from PIL import Image

BASE_DIR = r"E:\Trocr"
MANIFEST_DIR = os.path.join(BASE_DIR, "phase44a_training_package", "manifests")

def get_sha256(filepath):
    h = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def validate_manifests():
    print("=== VALIDATING PHASE 44A MANIFESTS ===")
    train_csv = os.path.join(MANIFEST_DIR, "train_manifest.csv")
    val_csv = os.path.join(MANIFEST_DIR, "validation_manifest.csv")
    test_csv = os.path.join(MANIFEST_DIR, "test_manifest_locked.csv")

    errors = []

    def load_manifest(path):
        rows = []
        if not os.path.exists(path):
            errors.append(f"Manifest missing: {path}")
            return rows
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        return rows

    train_rows = load_manifest(train_csv)
    val_rows = load_manifest(val_csv)
    test_rows = load_manifest(test_csv)

    print(f"Loaded train ({len(train_rows)}), val ({len(val_rows)}), test ({len(test_rows)}) rows.")

    train_shas = set()
    val_shas = set()
    test_shas = set()

    for r in train_rows:
        p = os.path.join(BASE_DIR, r["image_path"])
        if not os.path.exists(p):
            errors.append(f"Train image missing: {p}")
        if not r["transcription"]:
            errors.append(f"Train transcription missing: {r['image_id']}")
        sha = get_sha256(p)
        train_shas.add(sha)

    for r in val_rows:
        p = os.path.join(BASE_DIR, r["image_path"])
        if not os.path.exists(p):
            errors.append(f"Val image missing: {p}")
        if not r["transcription"]:
            errors.append(f"Val transcription missing: {r['image_id']}")
        if r.get("augmentation") == "1":
            errors.append(f"Validation augmentation forbidden: {r['image_id']}")
        sha = get_sha256(p)
        val_shas.add(sha)

    for r in test_rows:
        p = os.path.join(BASE_DIR, r["image_path"])
        if not os.path.exists(p):
            errors.append(f"Test image missing: {p}")
        if not r["transcription"]:
            errors.append(f"Test transcription missing: {r['image_id']}")
        if r.get("augmentation") == "1":
            errors.append(f"Test augmentation forbidden: {r['image_id']}")
        sha = get_sha256(p)
        test_shas.add(sha)

    # Overlap Checks
    train_test_overlap = train_shas.intersection(test_shas)
    val_test_overlap = val_shas.intersection(test_shas)
    train_val_overlap = train_shas.intersection(val_shas)

    if train_test_overlap:
        errors.append(f"TRAIN_TEST_EXACT_OVERLAP detected: {len(train_test_overlap)} items!")
    if val_test_overlap:
        errors.append(f"VAL_TEST_EXACT_OVERLAP detected: {len(val_test_overlap)} items!")

    if errors:
        print(f"FAILED: {len(errors)} errors found:")
        for err in errors[:10]:
            print(" -", err)
        sys.exit(1)
    else:
        print("ALL MANIFEST VALIDATIONS PASSED PERFECTLY!")

if __name__ == "__main__":
    validate_manifests()
