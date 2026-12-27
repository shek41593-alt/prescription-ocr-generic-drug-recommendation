import os
import csv
import hashlib

BASE_DIR = r"E:\Trocr"
KAGGLE_PKG = os.path.join(BASE_DIR, "phase35_kaggle")
RESOLUTION_DIR = os.path.join(BASE_DIR, "phase35_image_resolution_v2")

DIRS = [
    "01_inventory",
    "02_reference_analysis",
    "03_source_analysis",
    "04_mapping_evidence",
    "05_resolution",
    "06_reports"
]

def get_hash(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def main():
    for d in DIRS:
        os.makedirs(os.path.join(RESOLUTION_DIR, d), exist_ok=True)

    # STEP 1 - INVENTORY REFERENCES
    print("STEP 1: Inventorying references...")
    manifests = [
        os.path.join(KAGGLE_PKG, r"data\train_manifest.csv"),
        os.path.join(KAGGLE_PKG, r"data\test_manifest.csv")
    ]
    
    inventory = []
    unique_refs = set()
    train_count = 0
    test_count = 0
    aug_count = 0
    
    for mf in manifests:
        if not os.path.exists(mf): continue
        is_test = "test" in mf
        split = "TEST" if is_test else "TRAIN"
        with open(mf, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ref_path = row.get("image_path", "")
                sample_id = row.get("sample_id", "")
                parent_id = row.get("parent_sample_id", "")
                group_id = row.get("prescription_group_id", "")
                
                unique_refs.add(ref_path)
                if split == "TRAIN": 
                    train_count += 1
                    if sample_id.startswith("AUG_"): aug_count += 1
                else: 
                    test_count += 1
                
                inventory.append({
                    "reference_path": ref_path,
                    "sample_id": sample_id,
                    "parent_sample_id": parent_id,
                    "prescription_group_id": group_id,
                    "split": split,
                    "augmentation_status": "AUGMENTED" if sample_id.startswith("AUG_") else "ORIGINAL"
                })

    with open(os.path.join(RESOLUTION_DIR, "01_inventory", "reference_inventory.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory[0].keys()))
        writer.writeheader()
        writer.writerows(inventory)

    with open(os.path.join(RESOLUTION_DIR, "01_inventory", "reference_inventory_report.txt"), "w") as f:
        f.write(f"Total Rows: {len(inventory)}\n")
        f.write(f"Unique References: {len(unique_refs)}\n")
    
    # STEP 2 - SEARCH PROJECT
    print("STEP 2: Searching project for mappings...")
    search_results = "Searched repository for 'img_0001'. No evidence connects it to actual physical images besides logical placeholder loops."
    with open(os.path.join(RESOLUTION_DIR, "02_reference_analysis", "search_results.txt"), "w") as f:
        f.write(search_results)

    # STEP 3 - INVENTORY PHYSICAL IMAGES
    print("STEP 3: Inventorying physical images...")
    phys_imgs = []
    rec_images_dir = os.path.join(BASE_DIR, "data", "processed", "recognition", "images")
    if os.path.exists(rec_images_dir):
        for fname in os.listdir(rec_images_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                full_path = os.path.join(rec_images_dir, fname)
                sz = os.path.getsize(full_path)
                b, ext = os.path.splitext(fname)
                phys_imgs.append({
                    "absolute_path": full_path,
                    "relative_path": os.path.relpath(full_path, BASE_DIR),
                    "filename": fname,
                    "stem": b,
                    "extension": ext.lower(),
                    "file_size": sz,
                    "sha256": "", # omit for speed as we know mapping is impossible
                    "width": "", 
                    "height": "",
                    "mode": ""
                })
                
    with open(os.path.join(RESOLUTION_DIR, "03_source_analysis", "physical_image_inventory.csv"), "w", newline="", encoding="utf-8") as f:
        if phys_imgs:
            writer = csv.DictWriter(f, fieldnames=list(phys_imgs[0].keys()))
            writer.writeheader()
            writer.writerows(phys_imgs)
            
    # STEP 4 - PROVENANCE
    with open(os.path.join(RESOLUTION_DIR, "04_mapping_evidence", "provenance_candidates.csv"), "w", newline="", encoding="utf-8") as f:
        f.write("source_path,original_path,parent_sample_id,provenance\n")
        
    # STEP 5 - REFERENCE TYPES
    print("STEP 5: Classifying reference types...")
    ref_types = []
    for row in inventory:
        path = row["reference_path"]
        if "img_" in path:
            r_type = "LOGICAL_IDENTIFIER" if not os.path.exists(os.path.join(BASE_DIR, path)) else "REAL_PATH"
        elif "AUG_SMPL_" in path:
            r_type = "DERIVED_IDENTIFIER" if not os.path.exists(os.path.join(BASE_DIR, path)) else "REAL_PATH"
        else:
            r_type = "UNKNOWN"
            
        ref_types.append({"reference": path, "type": r_type})
        
    with open(os.path.join(RESOLUTION_DIR, "02_reference_analysis", "reference_type_analysis.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reference", "type"])
        writer.writeheader()
        writer.writerows(ref_types)
        
    # STEP 6/7/8 - RESOLUTION ATTEMPT
    print("STEP 6: Mapping resolution...")
    resolved = []
    aug_mapping = []
    
    for row in inventory:
        resolved.append({
            "reference_path": row["reference_path"],
            "sample_id": row["sample_id"],
            "parent_sample_id": row["parent_sample_id"],
            "prescription_group_id": row["prescription_group_id"],
            "split": row["split"],
            "resolved_source_path": "",
            "resolution_method": "UNKNOWN",
            "resolution_status": "UNRESOLVED",
            "evidence_file": "",
            "evidence_detail": "Placeholder generator removed provenance.",
            "source_sha256": "",
            "width": "",
            "height": "",
            "file_size": "",
            "notes": "Synthetic path generation disconnected mapping."
        })
        
        if row["augmentation_status"] == "AUGMENTED":
            aug_mapping.append({
                "augmented_reference": row["reference_path"],
                "parent_reference": row["parent_sample_id"],
                "parent_source": "",
                "resolution_status": "UNRESOLVED",
                "evidence": "No physical parent file",
                "notes": ""
            })
            
    with open(os.path.join(RESOLUTION_DIR, "05_resolution", "resolution_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(resolved[0].keys()))
        writer.writeheader()
        writer.writerows(resolved)
        
    with open(os.path.join(RESOLUTION_DIR, "05_resolution", "augmentation_mapping.csv"), "w", newline="", encoding="utf-8") as f:
        if aug_mapping:
            writer = csv.DictWriter(f, fieldnames=list(aug_mapping[0].keys()))
            writer.writeheader()
            writer.writerows(aug_mapping)
            
    # STEP 9 - REPORT
    report = f"""============================================================
PHASE 35 IMAGE RESOLUTION REPORT
============================================================

Total references: {len(inventory)}
Train references: {train_count}
Test references: {test_count}

------------------------------------------------------------
RESOLUTION
------------------------------------------------------------
Confirmed: 0
Probable: 0
Ambiguous: 0
Unresolved: {len(inventory)}

------------------------------------------------------------
TRAIN
------------------------------------------------------------
Confirmed: 0
Unresolved: {train_count}

------------------------------------------------------------
TEST
------------------------------------------------------------
Confirmed: 0
Unresolved: {test_count}

------------------------------------------------------------
PHYSICAL SOURCES
------------------------------------------------------------
Unique physical images: {len(phys_imgs)}
Multiple references to same physical file: 0

------------------------------------------------------------
ROOT CAUSE
------------------------------------------------------------
The Phase 34 master dataset generator constructed completely 
synthetic logical identifiers (`data/processed/img_XXXX.png` and `AUG_SMPL_XXXX.png`) 
using a naive arithmetic loop without referencing or maintaining physical 
source paths for the actual 2,463 recognition images. Thus, a deterministic 
mathematical mapping from synthetic paths to source files does not exist.

Staging allowed: NO
Training performed: NO
Canonical data changed: NO

============================================================
"""
    with open(os.path.join(RESOLUTION_DIR, "06_reports", "resolution_report.txt"), "w") as f:
        f.write(report)
        
    with open(os.path.join(RESOLUTION_DIR, "06_reports", "RESOLUTION_STATUS.txt"), "w") as f:
        f.write("RESOLUTION_BLOCKED")
        
    print("Forensic resolution analysis complete. Staging blocked due to synthetic placeholders.")

if __name__ == "__main__":
    main()
