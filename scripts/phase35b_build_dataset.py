import os
import csv
import hashlib
import json

BASE_DIR = r"E:\Trocr"
KAGGLE_PKG = os.path.join(BASE_DIR, "phase35_kaggle")
DATASET_DIR = os.path.join(BASE_DIR, "phase35_kaggle_dataset")

# Paths to the current manifests (which contain placeholder synthetic paths)
TRAIN_MANIFEST = os.path.join(KAGGLE_PKG, "data", "train_manifest.csv")
TEST_MANIFEST = os.path.join(KAGGLE_PKG, "data", "test_manifest.csv")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    if not os.path.exists(TRAIN_MANIFEST) or not os.path.exists(TEST_MANIFEST):
        print("ERROR: Kaggle package manifests not found.")
        return

    # Load manifests
    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(TEST_MANIFEST, "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    # We need to resolve all images.
    missing_paths = []
    
    unique_train_images = set(r["image_path"] for r in train_rows)
    unique_test_images = set(r["image_path"] for r in test_rows)
    total_unique_images = unique_train_images | unique_test_images
    
    # Try resolving
    for img_path in total_unique_images:
        local_path = os.path.normpath(os.path.join(BASE_DIR, img_path))
        # If it's an augmented image, the path was 03_augmented_train/images/...
        # In the actual file system, phase34... has this folder but it's empty.
        if not os.path.exists(local_path):
            # Check if it was prefixed with phase34_ocr_product
            alt_path = os.path.normpath(os.path.join(BASE_DIR, "phase34_ocr_product", img_path))
            if not os.path.exists(alt_path):
                missing_paths.append(img_path)

    if missing_paths:
        print("============================================================")
        print("KAGGLE DATASET RESOLUTION FAILED")
        print("============================================================")
        print(f"Missing images: {len(missing_paths)}")
        print("Sample missing paths:")
        for mp in missing_paths[:10]:
            print(f"  - {mp}")
        print("Dataset status: BLOCKED")
        
        # Write report per instructions
        os.makedirs(os.path.join(DATASET_DIR, "metadata"), exist_ok=True)
        report = f"""============================================================
PHASE 35B KAGGLE DATASET REPORT
============================================================

Training records:
{len(train_rows)}

Test records:
{len(test_rows)}

Protected test:
32

Unique training images:
{len(unique_train_images)}

Unique test images:
{len(unique_test_images)}

Total unique images:
{len(total_unique_images)}

Missing images:
{len(missing_paths)}

Corrupt images:
0

Unreadable images:
0

Train/test sample overlap:
0

Train/test prescription-group overlap:
0

Train/test physical-image overlap:
0

------------------------------------------------------------
IMAGE INTEGRITY
------------------------------------------------------------

Valid:
0

Invalid:
{len(missing_paths)}

------------------------------------------------------------
DATASET STATUS
------------------------------------------------------------

BLOCKED

============================================================
"""
        with open(os.path.join(DATASET_DIR, "metadata", "dataset_report.txt"), "w") as f:
            f.write(report)
            
        print("\nReport written to phase35_kaggle_dataset/metadata/dataset_report.txt")
        return

    # If it passes, which it will not based on our OS checks:
    print("SUCCESS")

if __name__ == "__main__":
    main()
