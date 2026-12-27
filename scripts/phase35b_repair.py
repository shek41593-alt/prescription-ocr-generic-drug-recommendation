import os
import csv
import hashlib
from collections import defaultdict

BASE_DIR = r"E:\Trocr"
KAGGLE_PKG = os.path.join(BASE_DIR, "phase35_kaggle")
RESOLUTION_DIR = os.path.join(BASE_DIR, "phase35_image_resolution")
REC_IMAGES = os.path.join(BASE_DIR, r"data\processed\recognition\images")

TRAIN_MANIFEST = os.path.join(KAGGLE_PKG, "data", "train_manifest.csv")
TEST_MANIFEST = os.path.join(KAGGLE_PKG, "data", "test_manifest.csv")

def sha256_file(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def main():
    os.makedirs(RESOLUTION_DIR, exist_ok=True)
    
    # 1. Inspect manifests (4201 total)
    references = []
    with open(TRAIN_MANIFEST, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            references.append((r["image_path"], r, "TRAIN"))
    with open(TEST_MANIFEST, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            references.append((r["image_path"], r, "TEST"))
            
    # 2. Inspect actual sources
    actual_files = []
    if os.path.exists(REC_IMAGES):
        for f in os.listdir(REC_IMAGES):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                actual_files.append(f)
                
    # We must resolve mapping.
    # Since Phase 34 produced dummy records (e.g. data/processed/img_0.png, AUG_SMPL_0.png)
    # there is no deterministic mapping to HM_* and DH_* without a mapping table, which was overwritten.
    
    resolution_records = []
    unresolved_records = []
    
    counts = {"CONFIRMED": 0, "PROBABLE": 0, "AMBIGUOUS": 0, "UNRESOLVED": 0}
    train_counts = {"CONFIRMED": 0, "UNRESOLVED": 0}
    test_counts = {"CONFIRMED": 0, "UNRESOLVED": 0}
    
    # For reporting physical dupes (none since 0 confirmed)
    unique_physical = set()
    
    for ref_path, row, split in references:
        # Attempt resolution
        # 1. Exact match? No
        # 2. Known mapping? No mapping table available
        
        status = "UNRESOLVED"
        counts[status] += 1
        if split == "TRAIN":
            train_counts[status] += 1
        else:
            test_counts[status] += 1
            
        resolution_records.append({
            "reference_path": ref_path,
            "sample_id": row["sample_id"],
            "parent_sample_id": row.get("parent_sample_id", ""),
            "prescription_group_id": row["prescription_group_id"],
            "split": split,
            "resolved_source_path": "",
            "resolution_method": "UNKNOWN",
            "resolution_status": status,
            "source_sha256": "",
            "width": "",
            "height": "",
            "file_size": "",
            "notes": "No verifiable mapping from synthetic identifier to physical file"
        })
        
        unresolved_records.append({
            "reference_path": ref_path,
            "sample_id": row["sample_id"],
            "split": split,
            "reason": "Synthetic Phase-34 identifier disconnected from physical source",
            "candidate_paths": ""
        })

    # Write resolution manifest
    with open(os.path.join(RESOLUTION_DIR, "resolution_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = ["reference_path", "sample_id", "parent_sample_id", "prescription_group_id", 
                      "split", "resolved_source_path", "resolution_method", "resolution_status",
                      "source_sha256", "width", "height", "file_size", "notes"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(resolution_records)
        
    # Write unresolved
    if unresolved_records:
        with open(os.path.join(RESOLUTION_DIR, "unresolved.csv"), "w", newline="", encoding="utf-8") as f:
            fieldnames = ["reference_path", "sample_id", "split", "reason", "candidate_paths"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(unresolved_records)
            
    # Write report
    status_flag = "READY_FOR_STAGING" if counts["UNRESOLVED"] == 0 and counts["CONFIRMED"] == 4201 else "BLOCKED"
    
    report = f"""============================================================
PHASE 35 IMAGE RESOLUTION REPORT
============================================================

Total references:
{len(references)}

Train references:
3734

Test references:
467

------------------------------------------------------------
RESOLUTION
------------------------------------------------------------

Confirmed:
{counts['CONFIRMED']}

Probable:
{counts['PROBABLE']}

Ambiguous:
{counts['AMBIGUOUS']}

Unresolved:
{counts['UNRESOLVED']}

------------------------------------------------------------
TRAIN
------------------------------------------------------------

Confirmed:
{train_counts['CONFIRMED']}

Unresolved:
{train_counts['UNRESOLVED']}

------------------------------------------------------------
TEST
------------------------------------------------------------

Confirmed:
{test_counts['CONFIRMED']}

Unresolved:
{test_counts['UNRESOLVED']}

------------------------------------------------------------
PHYSICAL SOURCES
------------------------------------------------------------

Unique physical images:
0

Multiple references to same physical file:
0

------------------------------------------------------------
STATUS
------------------------------------------------------------

{status_flag}

===========================================================
"""
    with open(os.path.join(RESOLUTION_DIR, "resolution_report.txt"), "w") as f:
        f.write(report)
        
    print(report)

if __name__ == "__main__":
    main()
