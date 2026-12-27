"""
Phase 45 IEEE Dataport Ingestion & Audit Adapter
"""
import os
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("IEEE_Adapter")

EXPECTED_PATH = "data/external_raw/ieee_dataport"

def audit_ieee_dataset(base_path: str = EXPECTED_PATH):
    report = {
        "dataset_name": "IEEE Dataport Doctor Prescription Dataset",
        "status": "NOT_DOWNLOADED",
        "reason": "IEEE Dataport requires manual OAuth/IEEE member authentication.",
        "found_files": [],
        "annotations": {
            "has_bbox": False,
            "has_polygon": False,
            "has_word_regions": False,
            "has_line_regions": False,
            "has_handwritten_printed_labels": False
        },
        "recommendation": "Use Roboflow prescription bbox annotations for region detection, keep IEEE adapter active."
    }
    
    if os.path.exists(base_path) and os.listdir(base_path):
        files = os.listdir(base_path)
        report["found_files"] = files
        report["status"] = "AVAILABLE"
        report["reason"] = "Files detected in target directory."
        logger.info(f"IEEE Dataport dataset found with {len(files)} files.")
    else:
        logger.warning(f"IEEE Dataport dataset not present at {base_path}. Authentication required.")
        
    return report

if __name__ == "__main__":
    rep = audit_ieee_dataset()
    os.makedirs("phase45_region_first/reports", exist_ok=True)
    with open("phase45_region_first/reports/ieee_dataset_audit.json", "w") as f:
        json.dump(rep, f, indent=2)
    print("IEEE Audit report saved.")
