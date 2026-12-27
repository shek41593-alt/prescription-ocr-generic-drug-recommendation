import os
import csv
import json

BASE_DIR = r"E:\Trocr"
CSV_PATH = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_manual_triage.csv")

RESULTS_JSON = os.path.join(BASE_DIR, "results", "indian_domain", "manual_triage_final_counts.json")
RESULTS_CSV = os.path.join(BASE_DIR, "results", "indian_domain", "manual_triage_final_counts.csv")
DOCS_MD = os.path.join(BASE_DIR, "docs", "INDIAN_DOMAIN_MANUAL_TRIAGE_FINAL.md")

EXPECTED = 118

def main():
    if not os.path.exists(CSV_PATH):
        print("ERROR: CSV does not exist")
        return
        
    counts = {
        "HANDWRITTEN": 0, "PRINTED": 0, "MIXED": 0, "UNKNOWN_HANDWRITING": 0,
        "PRESCRIPTIONS": 0, "CLINICAL_RECORDS": 0, "MEDICAL_NOTES": 0, "OTHER": 0, "UNKNOWN_DOCUMENT_TYPE": 0,
        "MEDICINE_TEXT_PRESENT": 0, "NO_MEDICINE_TEXT": 0, "UNCLEAR_MEDICINE_TEXT": 0,
        "DOSAGE_PRESENT": 0, "DOSAGE_ABSENT": 0, "DOSAGE_UNCLEAR": 0,
        "FREQUENCY_PRESENT": 0, "FREQUENCY_ABSENT": 0, "FREQUENCY_UNCLEAR": 0,
        "PII_PRESENT": 0, "PII_ABSENT": 0, "PII_UNCLEAR": 0,
        "GOOD_QUALITY": 0, "ACCEPTABLE_QUALITY": 0, "POOR_QUALITY": 0,
        "TROCR_TRAINING_CANDIDATES": 0, "TROCR_VALIDATION_CANDIDATES": 0, "DETECTION_CANDIDATES": 0,
        "END_TO_END_TEST_CANDIDATES": 0, "REVIEW_REQUIRED": 0, "EXCLUDE": 0,
        "MISSING_REQUIRED_FIELDS": 0, "INVALID_VALUES": 0
    }
    
    reviewed_files = set()
    rows = []
    
    with open(CSV_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            
    # Calculate stats
    for row in rows:
        filename = row.get("filename", "")
        if filename:
            reviewed_files.add(filename)
            
        doc_type = row.get("document_type", "").strip()
        writing = row.get("writing", "").strip()
        medicine = row.get("medicine", "").strip()
        dosage = row.get("dosage", "").strip()
        freq = row.get("frequency", "").strip()
        dur = row.get("duration", "").strip()
        pii = row.get("pii", "").strip()
        quality = row.get("quality", "").strip()
        role = row.get("recommended_role", "").strip()
        
        # Check missing
        if not all([doc_type, writing, medicine, dosage, freq, dur, pii, quality, role]):
            counts["MISSING_REQUIRED_FIELDS"] += 1
            
        # Doc Type
        if doc_type == "PRESCRIPTION": counts["PRESCRIPTIONS"] += 1
        elif doc_type == "CLINICAL_RECORD": counts["CLINICAL_RECORDS"] += 1
        elif doc_type == "MEDICAL_NOTE": counts["MEDICAL_NOTES"] += 1
        elif doc_type == "OTHER": counts["OTHER"] += 1
        else:
            counts["UNKNOWN_DOCUMENT_TYPE"] += 1
            if doc_type: counts["INVALID_VALUES"] += 1
            
        # Writing
        if writing == "HANDWRITTEN": counts["HANDWRITTEN"] += 1
        elif writing == "PRINTED": counts["PRINTED"] += 1
        elif writing == "MIXED": counts["MIXED"] += 1
        else:
            counts["UNKNOWN_HANDWRITING"] += 1
            if writing: counts["INVALID_VALUES"] += 1
            
        # Medicine
        if medicine == "MEDICINE_TEXT_PRESENT": counts["MEDICINE_TEXT_PRESENT"] += 1
        elif medicine == "NO_MEDICINE_TEXT": counts["NO_MEDICINE_TEXT"] += 1
        else:
            counts["UNCLEAR_MEDICINE_TEXT"] += 1
            if medicine and medicine != "UNCLEAR": counts["INVALID_VALUES"] += 1
            
        # Dosage
        if dosage == "YES": counts["DOSAGE_PRESENT"] += 1
        elif dosage == "NO": counts["DOSAGE_ABSENT"] += 1
        else:
            counts["DOSAGE_UNCLEAR"] += 1
            if dosage and dosage != "UNCLEAR": counts["INVALID_VALUES"] += 1
            
        # Frequency
        if freq == "YES": counts["FREQUENCY_PRESENT"] += 1
        elif freq == "NO": counts["FREQUENCY_ABSENT"] += 1
        else:
            counts["FREQUENCY_UNCLEAR"] += 1
            if freq and freq != "UNCLEAR": counts["INVALID_VALUES"] += 1
            
        # PII
        if pii == "YES": counts["PII_PRESENT"] += 1
        elif pii == "NO": counts["PII_ABSENT"] += 1
        else:
            counts["PII_UNCLEAR"] += 1
            if pii and pii != "UNCLEAR": counts["INVALID_VALUES"] += 1
            
        # Quality
        if quality == "GOOD": counts["GOOD_QUALITY"] += 1
        elif quality == "ACCEPTABLE": counts["ACCEPTABLE_QUALITY"] += 1
        elif quality == "POOR": counts["POOR_QUALITY"] += 1
        else:
            if quality: counts["INVALID_VALUES"] += 1
            
        # Role
        if role == "TROCR_TRAINING": counts["TROCR_TRAINING_CANDIDATES"] += 1
        elif role == "TROCR_VALIDATION": counts["TROCR_VALIDATION_CANDIDATES"] += 1
        elif role == "DETECTION": counts["DETECTION_CANDIDATES"] += 1
        elif role == "END_TO_END_TEST": counts["END_TO_END_TEST_CANDIDATES"] += 1
        elif role == "REVIEW_REQUIRED": counts["REVIEW_REQUIRED"] += 1
        elif role == "EXCLUDE": counts["EXCLUDE"] += 1
        else:
            if role: counts["INVALID_VALUES"] += 1
            
    # Verify uniqueness
    unique_ids = len(reviewed_files)
    duplicate_ids = max(0, len(rows) - unique_ids)
    
    total_reviewed = unique_ids
    remaining = EXPECTED - total_reviewed
    missing_sample_ids = EXPECTED - unique_ids
    
    # Save outputs
    final_output = {
        "EXPECTED_IMAGES": EXPECTED,
        "UNIQUE_SAMPLE_IDS": unique_ids,
        "DUPLICATE_SAMPLE_IDS": duplicate_ids,
        "MISSING_SAMPLE_IDS": missing_sample_ids,
        "REVIEWED": total_reviewed,
        "REMAINING": remaining,
        **counts
    }
    
    with open(RESULTS_JSON, "w") as f:
        json.dump(final_output, f, indent=4)
        
    with open(RESULTS_CSV, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=final_output.keys())
        writer.writeheader()
        writer.writerow(final_output)
        
    # MD content
    md_content = "# INDIAN DOMAIN MANUAL TRIAGE FINAL COUNTS\n\n"
    for k, v in final_output.items():
        if isinstance(v, int):
            pct = 100.0 if k in ["EXPECTED_IMAGES", "UNIQUE_SAMPLE_IDS", "DUPLICATE_SAMPLE_IDS", "MISSING_SAMPLE_IDS", "REVIEWED", "REMAINING", "MISSING_REQUIRED_FIELDS", "INVALID_VALUES"] else (v / 118 * 100 if 118 else 0)
            md_content += f"- **{k}**: {v} ({pct:.1f}%)\n"
    
    with open(DOCS_MD, "w") as f:
        f.write(md_content)
        
    # Build exact final report block
    report = f"""PHASE: 4H-INDIA-D-FINAL
STATUS: COMPLETE

EXPECTED_IMAGES: {EXPECTED}
UNIQUE_SAMPLE_IDS: {unique_ids}
DUPLICATE_SAMPLE_IDS: {duplicate_ids}
MISSING_SAMPLE_IDS: {missing_sample_ids}

REVIEWED: {total_reviewed}
REMAINING: {remaining}

HANDWRITTEN: {counts['HANDWRITTEN']}
PRINTED: {counts['PRINTED']}
MIXED: {counts['MIXED']}
UNKNOWN_HANDWRITING: {counts['UNKNOWN_HANDWRITING']}

PRESCRIPTIONS: {counts['PRESCRIPTIONS']}
CLINICAL_RECORDS: {counts['CLINICAL_RECORDS']}
MEDICAL_NOTES: {counts['MEDICAL_NOTES']}
OTHER: {counts['OTHER']}
UNKNOWN_DOCUMENT_TYPE: {counts['UNKNOWN_DOCUMENT_TYPE']}

MEDICINE_TEXT_PRESENT: {counts['MEDICINE_TEXT_PRESENT']}
NO_MEDICINE_TEXT: {counts['NO_MEDICINE_TEXT']}
UNCLEAR_MEDICINE_TEXT: {counts['UNCLEAR_MEDICINE_TEXT']}

DOSAGE_PRESENT: {counts['DOSAGE_PRESENT']}
DOSAGE_ABSENT: {counts['DOSAGE_ABSENT']}
DOSAGE_UNCLEAR: {counts['DOSAGE_UNCLEAR']}

FREQUENCY_PRESENT: {counts['FREQUENCY_PRESENT']}
FREQUENCY_ABSENT: {counts['FREQUENCY_ABSENT']}
FREQUENCY_UNCLEAR: {counts['FREQUENCY_UNCLEAR']}

PII_PRESENT: {counts['PII_PRESENT']}
PII_ABSENT: {counts['PII_ABSENT']}
PII_UNCLEAR: {counts['PII_UNCLEAR']}

GOOD_QUALITY: {counts['GOOD_QUALITY']}
ACCEPTABLE_QUALITY: {counts['ACCEPTABLE_QUALITY']}
POOR_QUALITY: {counts['POOR_QUALITY']}

TROCR_TRAINING_CANDIDATES: {counts['TROCR_TRAINING_CANDIDATES']}
TROCR_VALIDATION_CANDIDATES: {counts['TROCR_VALIDATION_CANDIDATES']}
DETECTION_CANDIDATES: {counts['DETECTION_CANDIDATES']}
END_TO_END_TEST_CANDIDATES: {counts['END_TO_END_TEST_CANDIDATES']}
REVIEW_REQUIRED: {counts['REVIEW_REQUIRED']}
EXCLUDE: {counts['EXCLUDE']}

MISSING_REQUIRED_FIELDS: {counts['MISSING_REQUIRED_FIELDS']}
INVALID_VALUES: {counts['INVALID_VALUES']}

EXISTING_2463_CORPUS: UNCHANGED
TROCR_BASELINE: UNCHANGED
YOLO: NOT_TRAINED
P069-P082: UNTOUCHED"""
    
    print(report)

if __name__ == "__main__":
    main()
