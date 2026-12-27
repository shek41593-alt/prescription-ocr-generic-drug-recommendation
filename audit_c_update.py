import os
import shutil
import csv
import json

BASE_DIR = r"E:\Trocr"
METADATA_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "metadata")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "indian_domain")
CLEAN_DATASET_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "clean")

os.makedirs(CLEAN_DATASET_DIR, exist_ok=True)

UNIQUE_INVENTORY_FILE = os.path.join(RESULTS_DIR, "unique_image_inventory.csv")
MANIFEST_FILE = os.path.join(METADATA_DIR, "indian_domain_manifest.csv")

def main():
    # Read unique images
    unique_images = []
    with open(UNIQUE_INVENTORY_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            unique_images.append(row)
            
    # Copy to clean derived dataset and assign provenance
    updated_records = []
    
    for i, img in enumerate(unique_images):
        src_path = os.path.join(BASE_DIR, img['original_path'].replace('/', '\\'))
        dest_filename = f"{img['sample_id']}{img['extension']}"
        dest_path = os.path.join(CLEAN_DATASET_DIR, dest_filename)
        
        # Copy to derived dataset
        shutil.copy2(src_path, dest_path)
        
        # Determine provenance
        provenance = "ORIGINAL_INDIAN_DOMAIN" if i < 102 else "INTENTIONALLY_ADDED_ADDITIONAL_INDIAN_DOMAIN"
        
        updated_records.append({
            "sample_id": img['sample_id'],
            "source": "indian_domain",
            "image_path": os.path.relpath(dest_path, BASE_DIR).replace('\\', '/'),
            "original_path": img['original_path'],
            "document_type": "PENDING",
            "handwriting_type": "PENDING",
            "medicine_region_present": "PENDING",
            "dosage_present": "PENDING",
            "frequency_present": "PENDING",
            "duration_present": "PENDING",
            "writer_id": "UNVERIFIED",
            "document_id": "UNVERIFIED",
            "pii_present": "PENDING",
            "deidentification_status": "PENDING",
            "provenance_status": provenance,
            "consent_status": "UNVERIFIED",
            "license_status": "UNVERIFIED",
            "quality_status": "VALID",
            "recommended_role": "PENDING"
        })
        
    # Update manifest
    headers = updated_records[0].keys()
    with open(MANIFEST_FILE, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(updated_records)
        
if __name__ == "__main__":
    main()
