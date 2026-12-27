"""
Phase 52 Evaluation Manifest Generator
Builds phase52_final_validation/manifests/evaluation_manifest.csv
Categorizes prescription images into Sets A (Locked Test Set), B (Real Prescriptions), C (Yenepoya Prescription), D (Indian Corpus)
"""
import os
import csv
import glob

def generate_manifest():
    manifest_dir = "phase52_final_validation/manifests"
    os.makedirs(manifest_dir, exist_ok=True)
    manifest_path = os.path.join(manifest_dir, "evaluation_manifest.csv")

    records = []

    # 1. Real Test Images in test_images/
    test_img_dir = "test_images"
    if os.path.exists(test_img_dir):
        img_files = sorted(glob.glob(os.path.join(test_img_dir, "*.jpg")) + glob.glob(os.path.join(test_img_dir, "*.png")))
        for idx, img_path in enumerate(img_files):
            basename = os.path.basename(img_path)
            img_id = f"test_img_{idx+1:03d}"
            
            if "prescription_03" in basename:
                origin = "Yenepoya Medical College Hospital"
                p_type = "HANDWRITTEN_MEDICINES"
                set_type = "SET_C_YENEPOYA"
            else:
                origin = "Indian Real Prescription Corpus"
                p_type = "MIXED_PRESCRIPTION"
                set_type = "SET_B_REAL_PRESCRIPTIONS"

            records.append({
                "image_id": img_id,
                "image_path": img_path,
                "dataset_source": "test_images_folder",
                "origin": origin,
                "prescription_type": p_type,
                "is_locked_test": "FALSE",
                "ground_truth_available": "FALSE", # No full-page ground truth transcript available for test_images
                "group_id": set_type,
                "evaluation_eligible": "TRUE"
            })

    # 2. Check for locked test set manifest if available
    locked_csv = "data/indian_real/metadata/prescription_metadata.csv"
    if os.path.exists(locked_csv):
        with open(locked_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = row.get("image_path", "")
                if img_path and os.path.exists(img_path):
                    records.append({
                        "image_id": row.get("image_id", f"loc_{len(records)+1}"),
                        "image_path": img_path,
                        "dataset_source": "data_indian_real_corpus",
                        "origin": "Indian Prescription Corpus",
                        "prescription_type": row.get("prescription_type", "HANDWRITTEN"),
                        "is_locked_test": "TRUE" if row.get("split") == "test" else "FALSE",
                        "ground_truth_available": "TRUE" if row.get("transcription") else "FALSE",
                        "group_id": "SET_A_LOCKED_TEST" if row.get("split") == "test" else "SET_D_INDIAN_CORPUS",
                        "evaluation_eligible": "TRUE"
                    })

    # Write out evaluation manifest
    headers = [
        "image_id", "image_path", "dataset_source", "origin", 
        "prescription_type", "is_locked_test", "ground_truth_available", 
        "group_id", "evaluation_eligible"
    ]

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)

    print(f"[MANIFEST] Generated evaluation manifest with {len(records)} records at {manifest_path}")

if __name__ == "__main__":
    generate_manifest()
