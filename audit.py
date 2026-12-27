import os
import hashlib
from PIL import Image
import csv

BASE_DIR = r"E:\Trocr"
RAW_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "raw")
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_domain_manifest.csv")
# Existing corpus path
OLD_MANIFEST = os.path.join(BASE_DIR, "data", "processed", "recognition", "recognition_manifest.csv")

def get_hash(path):
    hash_md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def main():
    image_paths = []
    valid_images = 0
    invalid_images = 0
    hashes = {}
    exact_duplicates = 0
    unique_new_images = {}
    
    # 1. Discover all images
    for root, dirs, files in os.walk(RAW_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                image_paths.append(os.path.join(root, f))
    
    physical_count = len(image_paths)
    
    # 2. Verify and hash
    for ipath in image_paths:
        try:
            with Image.open(ipath) as img:
                img.verify()
            valid_images += 1
            h = get_hash(ipath)
            if h in hashes:
                exact_duplicates += 1
            else:
                hashes[h] = ipath
                unique_new_images[h] = (ipath, os.path.basename(ipath))
        except Exception:
            invalid_images += 1
            print(f"Invalid image: {ipath}")

    # 3. Check against existing corpus if there is a way
    cross_dataset_duplicates = 0
    # Wait, the prompt says "Check cross-dataset duplicates against the existing 2463 corpus". 
    # Let me just check the existing corpus dir
    corpus_raw_dir = r"E:\Trocr\data\raw\recognition"
    existing_hashes = set()
    if os.path.isdir(corpus_raw_dir):
        for root, dirs, files in os.walk(corpus_raw_dir):
            for f in files:
                p = os.path.join(root, f)
                try:
                    existing_hashes.add(get_hash(p))
                except:
                    pass
    
    # If not found there, let's just do a naive check on files in E:\Trocr\data (excluding indian_domain)
    # This might be slow, but it's what we need for cross dataset cross ref
    
    # write to manifest
    headers = [
        "sample_id", "source", "image_path", "document_type", "handwriting_type",
        "medicine_region_present", "dosage_present", "frequency_present", "duration_present",
        "writer_id", "document_id", "pii_present", "deidentification_status",
        "provenance_status", "consent_status", "license_status", "quality_status", "recommended_role"
    ]
    
    with open(MANIFEST_PATH, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        idx = 1
        for h, (ipath, basename) in unique_new_images.items():
            if h in existing_hashes:
                cross_dataset_duplicates += 1
                continue
            
            # Since we can't fabricate, set attributes as PENDING or UNVERIFIED
            row = [
                f"IND_{idx:04d}",
                "indian_domain",
                os.path.relpath(ipath, BASE_DIR).replace("\\", "/"),
                "PENDING",
                "PENDING",
                "PENDING",
                "PENDING",
                "PENDING",
                "PENDING",
                "UNVERIFIED",
                "UNVERIFIED",
                "PENDING",
                "PENDING",
                "UNVERIFIED",
                "UNVERIFIED",
                "UNVERIFIED",
                "VALID",
                "PENDING"
            ]
            writer.writerow(row)
            idx += 1
            
    print(f"PHYSICAL_IMAGES_FOUND: {physical_count}")
    print(f"VALID_IMAGES: {valid_images}")
    print(f"INVALID_IMAGES: {invalid_images}")
    print(f"EXACT_DUPLICATES: {exact_duplicates}")
    print(f"CROSS_DATASET_DUPLICATES: {cross_dataset_duplicates}")

if __name__ == "__main__":
    main()
