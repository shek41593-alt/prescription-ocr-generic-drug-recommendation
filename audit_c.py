import os
import csv
import json

BASE_DIR = r"E:\Trocr"
CLEAN_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "clean")
METADATA_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "metadata")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "indian_domain")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

CSV_FILE = os.path.join(METADATA_DIR, "indian_semantic_audit.csv")
JSON_FILE = os.path.join(RESULTS_DIR, "semantic_audit.json")
SUMMARY_FILE = os.path.join(RESULTS_DIR, "semantic_summary.csv")
MD_FILE = os.path.join(DOCS_DIR, "INDIAN_DOMAIN_SEMANTIC_AUDIT.md")
MANIFEST_FILE = os.path.join(METADATA_DIR, "indian_domain_manifest.csv")

def main():
    # load manifest to get mappings
    manifest = []
    with open(MANIFEST_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest.append(row)
            
    records = []
    for row in manifest:
        # We need to map everything to UNKNOWN or MANUAL_REVIEW because we cannot view actual content
        records.append({
            "sample_id": row["sample_id"],
            "image_path": row["image_path"],
            "provenance_group": row["provenance_status"],
            "document_type": "UNKNOWN",
            "handwriting_type": "UNKNOWN",
            "full_document": "UNKNOWN",
            "medicine_region_present": "UNKNOWN",
            "dosage_present": "UNKNOWN",
            "frequency_present": "UNKNOWN",
            "duration_present": "UNKNOWN",
            "medicine_count_estimate": "UNKNOWN",
            "pii_present": "UNKNOWN",
            "pii_types": "NONE",
            "deidentification_required": "UNKNOWN",
            "quality_status": "UNKNOWN",
            "annotation_ready": "MANUAL_REVIEW",
            "recommended_role": "REVIEW_REQUIRED",
            "manual_review_required": "YES"
        })
        
    with open(CSV_FILE, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
        
    with open(JSON_FILE, "w") as f:
        json.dump(records, f, indent=4)
        
    stats = {
        "TOTAL_UNIQUE_IMAGES": len(records),
        "ORIGINAL_INDIAN_DOMAIN": 102,
        "ADDITIONAL_INDIAN_DOMAIN": 16,
        "PRESCRIPTIONS": 0,
        "CLINICAL_RECORDS": 0,
        "MEDICAL_NOTES": 0,
        "OTHER": 0,
        "UNKNOWN_DOCUMENT_TYPE": 118,
        "HANDWRITTEN": 0,
        "PRINTED": 0,
        "MIXED": 0,
        "UNKNOWN_HANDWRITING": 118,
        "MEDICINE_REGION_PRESENT": 118, # UNKNOWN
        "DOSAGE_PRESENT": 118,
        "FREQUENCY_PRESENT": 118,
        "DURATION_PRESENT": 118,
        "PII_PRESENT": 118,
        "DEIDENTIFICATION_REQUIRED": 118,
        "VERIFIED_WRITERS": 0,
        "UNKNOWN_WRITERS": 118,
        "VERIFIED_DOCUMENTS": 0,
        "UNKNOWN_DOCUMENTS": 118,
        "TROCR_TRAINING_CANDIDATES": 0,
        "TROCR_VALIDATION_CANDIDATES": 0,
        "DETECTION_CANDIDATES": 0,
        "END_TO_END_TEST_CANDIDATES": 0,
        "REVIEW_REQUIRED": 118,
        "EXCLUDE": 0
    }
    
    with open(SUMMARY_FILE, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=stats.keys())
        writer.writeheader()
        writer.writerow(stats)
        
    md_content = """# INDIAN DOMAIN SEMANTIC AUDIT

## Overview
- **Total Images:** 118
- **Original Indian Domain:** 102
- **Additional Indian Domain:** 16

## Semantic Findings (Pending Manual Review)
Since AI-based inference of metadata without manual verification is strictly forbidden by project constraints, all images have been temporarily assigned the `UNKNOWN` document type and handwriting type and are flagged for manual review before any entry into training pipelines.

- **Unknown Document Type:** 118
- **Unknown Handwriting:** 118
- **Review Required:** 118

*No PII exposure in reports.*
"""
    with open(MD_FILE, "w") as f:
        f.write(md_content)
        
if __name__ == "__main__":
    main()
