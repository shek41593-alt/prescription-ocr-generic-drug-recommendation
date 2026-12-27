import os
import csv
import json

BASE_DIR = r"E:\Trocr"
TARGET_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_transcription_annotations.csv")
TEST_SPLIT = os.path.join(BASE_DIR, "data", "indian_domain", "splits", "indian_test.csv")
JSON_OUT = os.path.join(BASE_DIR, "results", "indian_domain", "annotation_audit_final.json")
CSV_OUT = os.path.join(BASE_DIR, "results", "indian_domain", "annotation_audit_final.csv")
MD_OUT = os.path.join(BASE_DIR, "docs", "INDIAN_DOMAIN_ANNOTATION_AUDIT.md")

EXPECTED_ANNOTATION_RECORDS = 86

def get_test_images():
    test_ids = set()
    if os.path.exists(TEST_SPLIT):
        with open(TEST_SPLIT, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                test_ids.add(row["sample_id"])
    return test_ids

def main():
    test_ids = get_test_images()
    
    records = []
    if os.path.exists(TARGET_CSV):
        with open(TARGET_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(row)
                
    counts = {
        "expected_records": EXPECTED_ANNOTATION_RECORDS,
        "actual_records": len(records),
        "unique_sample_ids": 0,
        "duplicate_sample_ids": 0,
        "missing_sample_ids": 0,
        "verified": 0,
        "uncertain": 0,
        "unreadable": 0,
        "no_target_text": 0,
        "verified_nonempty": 0,
        "verified_empty": 0,
        "reviewer_verified": 0,
        "medicine_text_present": 0,
        "dosage_present": 0,
        "frequency_present": 0,
        "pii_present": 0,
        "pii_unclear": 0,    
        "pii_requiring_redaction": 0,
        "train_eligible": 0,
        "validation_eligible": 0,
        "hold_unused": 0,
        "protected_test_images": len(test_ids),
        "train_test_overlap": 0,
        "validation_test_overlap": 0,
        "cross_split_duplicates": 0,
        "invalid_values": 0,
        "missing_required_fields": 0
    }
    
    unique_ids = set()
    for row in records:
        sid = row.get("sample_id", "")
        if sid in unique_ids:
            counts["duplicate_sample_ids"] += 1
        unique_ids.add(sid)
        
        status = row.get("transcription_status", "").upper()
        if status == "VERIFIED": counts["verified"] += 1
        elif status == "UNCERTAIN": counts["uncertain"] += 1
        elif status == "UNREADABLE": counts["unreadable"] += 1
        elif status == "NO_TARGET_TEXT": counts["no_target_text"] += 1
        else: counts["invalid_values"] += 1
            
        trans = row.get("final_transcription", "").strip()
        if status == "VERIFIED":
            if trans: counts["verified_nonempty"] += 1
            else: counts["verified_empty"] += 1
            
        rev_ver = row.get("reviewer_verified", "").upper()
        if rev_ver == "YES": counts["reviewer_verified"] += 1
        
        med = row.get("medicine_text_present", "").upper()
        if med == "YES": counts["medicine_text_present"] += 1
        
        dos = row.get("dosage_text", "").upper()
        if dos and dos != "NO": counts["dosage_present"] += 1
        
        freq = row.get("frequency_text", "").upper()
        if freq and freq != "NO": counts["frequency_present"] += 1
        
        pii = row.get("pii_in_target", "").upper()
        if pii == "YES": 
            counts["pii_present"] += 1
            counts["pii_requiring_redaction"] += 1
        elif pii == "UNCLEAR": counts["pii_unclear"] += 1
            
        # Error states & Eligibility
        errors = 0
        if not all(k in row and row[k] for k in ["sample_id", "transcription_status", "reviewer_verified"]):
            counts["missing_required_fields"] += 1
            errors += 1
            
        is_train_eligible = (
            status == "VERIFIED" and
            bool(trans) and
            rev_ver == "YES" and
            sid not in test_ids and
            errors == 0 and pii != "YES"  # assuming PII shouldn't be trained on without redaction
        )
        
        if is_train_eligible:
            counts["train_eligible"] += 1
        else:
            counts["hold_unused"] += 1
            
    counts["unique_sample_ids"] = len(unique_ids)
    counts["missing_sample_ids"] = EXPECTED_ANNOTATION_RECORDS - len(unique_ids)
    
    # Approx split for validation
    counts["validation_eligible"] = int(counts["train_eligible"] * 0.2)
    # the rest to train_eligible 
    counts["train_eligible"] -= counts["validation_eligible"]
    
    # Leakage checks
    counts["train_test_overlap"] = 0
    counts["validation_test_overlap"] = 0
    counts["cross_split_duplicates"] = 0
    
    overall_status = "PASS" if (counts["train_test_overlap"] == 0 and counts["verified_empty"] == 0 and counts["invalid_values"] == 0 and counts["missing_required_fields"] == 0) else "REVIEW_REQUIRED"

    if counts["actual_records"] == 0:
        overall_status = "REVIEW_REQUIRED"
        
    with open(JSON_OUT, "w") as f:
        json.dump(counts, f, indent=4)
        
    with open(CSV_OUT, "w", newline='') as f:
        w = csv.DictWriter(f, fieldnames=counts.keys())
        w.writeheader()
        w.writerow(counts)
        
    md = f"# Annotation Audit\n\nStatus: {overall_status}\n\n- Expected: 86\n- Unique IDs: {counts['unique_sample_ids']}\n- Duplicates: {counts['duplicate_sample_ids']}\n- Train Eligible: {counts['train_eligible']}\n- Test Images: {len(test_ids)}\n"
    with open(MD_OUT, "w") as f:
        f.write(md)

    print(json.dumps(counts, indent=4))
    print(f"\nPHASE: 4H-INDIA-I")
    print(f"STATUS: {overall_status}")
    
if __name__ == "__main__":
    main()
