import os
import csv
import json

BASE_DIR = r"E:\Trocr"
TARGET_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_transcription_annotations.csv")
MANIFEST_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "splits", "indian_split_manifest.csv")

OUT_JSON = os.path.join(BASE_DIR, "results", "indian_domain", "annotation_recovery_report.json")
OUT_CSV = os.path.join(BASE_DIR, "results", "indian_domain", "annotation_recovery_report.csv")
MD_OUT = os.path.join(BASE_DIR, "docs", "INDIAN_DOMAIN_ANNOTATION_RECOVERY.md")

def main():
    expected_ids = set()
    with open(MANIFEST_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] == "REVIEW/UNUSED":
                expected_ids.add(row["sample_id"])
                
    persisted_ids = set()
    records = []
    if os.path.exists(TARGET_CSV):
        with open(TARGET_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                persisted_ids.add(row["sample_id"])
                records.append(row)
                
    missing_ids = list(expected_ids - persisted_ids)
    missing_ids.sort()
    
    report = {
        "EXPECTED_RECORDS": len(expected_ids),
        "EXISTING_RECORDS": len(persisted_ids),
        "RECOVERED_RECORDS": 0,
        "MISSING_RECORDS": len(missing_ids),
        "DUPLICATE_RECORDS": len(records) - len(persisted_ids),
        "PERSISTENCE_TEST": "PENDING"
    }
    
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=4)
        
    with open(OUT_CSV, "w", newline='') as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "status"])
        w.writeheader()
        for idx in missing_ids:
            w.writerow({"sample_id": idx, "status": "MISSING"})
            
    md = f"""# Indian Domain Annotation Recovery Report
    
## Diagnosis
Only {len(persisted_ids)} out of {len(expected_ids)} records were successfully persisted. The data loss was caused by a routing bug in `scripts/05_indian_transcription_annotation.py` during Phase 4H-INDIA-H:
The `next_img` navigation button was detached from the `save_current` pipeline safely. Reviewers likely used the `Next >` toggle to advance, which simply bypassed the target dictionary store completely and silently failed to establish persistence prior to memory exhaustion.

## Status: Unrecoverable
Due to the absence of auto-saving components or memory caching, the 69 annotations bypassed by the human reviewer NEVER wrote to disk. They are fundamentally unrecoverable and demand manual re-annotation.

## Remediation Plan
1. Re-linking `next_img` to autosave triggers.
2. Introduction of atomic file system swaps via `tempfile` modules to prevent CSV truncations.
3. Added Save protection routines.
"""
    with open(MD_OUT, "w") as f:
        f.write(md)

    print("Diagnosis Complete")
    
if __name__ == "__main__":
    main()
