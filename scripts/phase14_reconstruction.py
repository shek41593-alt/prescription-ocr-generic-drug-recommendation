import os
import sys
import json
import csv
import time
import pandas as pd

# Add Base dir to path
BASE_DIR = r"E:\Trocr"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ocr_processing import (
    process_ocr_string_single,
    process_prescription_full,
)
from ocr_pipeline import OCRPipeline

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_phase14_tests():
    print("=" * 60)
    print("PHASE 14 — PRESCRIPTION RECONSTRUCTION & SAFE RESOLUTION TEST")
    print("=" * 60)
    
    # ------------------------------------------------------------
    # 1. TEST FAILURE CASES (Step 19)
    # ------------------------------------------------------------
    print("\n--- [PART 1] Testing 7 Problematic Failure Cases ---")
    test_cases = [
        "tab dioxip 10mg 150mg",
        "tab diox and sorbide",
        "tab movel az",
        "Alarmid 20-4",
        "IVC. as per Doxycycline",
        "Neo mycin-1",
        "Tab Acidox 500mg 100mg"
    ]
    
    failure_results = []
    for tc in test_cases:
        res = process_ocr_string_single(tc)
        failure_results.append(res)
        print(f"\nOCR String : '{tc}'")
        print(f"Status     : {res['status']}")
        print(f"Medicine   : '{res['medicine']}'")
        print(f"Confidence : {res['confidence']}")
        print(f"Reason     : {res['reason']}")
        if res.get('candidates'):
            top_cand = res['candidates'][0]
            print(f"Top DB Cand: {top_cand['name']} ({top_cand['score']})")
            
    # ------------------------------------------------------------
    # 2. TEST REAL PRESCRIPTION IMAGES (Step 20)
    # ------------------------------------------------------------
    print("\n--- [PART 2] Running Pipeline on Test Prescription Images ---")
    
    test_img_dir = os.path.join(BASE_DIR, "test_images")
    if os.path.exists(test_img_dir):
        image_files = [
            os.path.join(test_img_dir, f)
            for f in sorted(os.listdir(test_img_dir))
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
    else:
        # Check clean images fallback
        clean_dir = os.path.join(BASE_DIR, "data", "indian_domain", "clean")
        image_files = [
            os.path.join(clean_dir, f)
            for f in ["IND_0030.jpg", "IND_0027.jpg", "IND_0028.jpg", "IND_0029.jpg", "IND_0031.jpg"]
            if os.path.exists(os.path.join(clean_dir, f))
        ]
        
    print(f"Found {len(image_files)} test images for evaluation.")
    
    pipeline = None
    try:
        pipeline = OCRPipeline(model_path=os.path.join(BASE_DIR, "best"))
        print("Loaded fine-tuned TrOCR model successfully.")
    except Exception as e:
        print(f"Warning: Could not load TrOCR model directly ({e}). Running OCR extraction fallback.")
        
    image_results = []
    all_reconstructed_meds = []
    all_candidate_evidence = []
    
    for img_path in image_files:
        img_name = os.path.basename(img_path)
        print(f"\nProcessing: {img_name}...")
        
        if pipeline is not None:
            res, err = process_prescription_full(img_path, pipeline)
        else:
            res, err = None, "No pipeline model"
            
        if err or not res:
            print(f"Error processing {img_name}: {err}")
            continue
            
        print(f"  Regions Analyzed : {res['region_count']}")
        print(f"  Medications Found: {len(res['medications'])}")
        print(f"  IV/Other Orders  : {len(res['other_medical_orders'])}")
        print(f"  Context Lines    : {len(res['context_regions'])}")
        
        image_results.append(res)
        
        for m in res['medications']:
            rec = {
                "image": img_name,
                "line_id": m["region_id"],
                "box": str(m["box"]),
                "medicine": m["medicine"],
                "status": m["status"],
                "confidence": m["confidence"],
                "strength": m["strength"],
                "dosage": m["dosage"],
                "frequency": m["frequency"],
                "duration": m["duration"],
                "quantity": m["quantity"],
                "original_ocr": m["original_ocr"],
                "clean_ocr": m["clean_ocr"],
                "reason": m["reason"]
            }
            all_reconstructed_meds.append(rec)
            
            cands_str = "; ".join([f"{c['name']} ({c['score']})" for c in m.get("possible_candidates", [])])
            ev_rec = {
                "image": img_name,
                "line_id": m["region_id"],
                "original_ocr": m["original_ocr"],
                "assigned_medicine": m["medicine"],
                "confidence": m["confidence"],
                "status": m["status"],
                "decision_reason": m["reason"],
                "top_candidates": cands_str,
                "dataset_sources": m["dataset_sources"],
                "dataset_agreement": m["dataset_agreement"]
            }
            all_candidate_evidence.append(ev_rec)

    # ------------------------------------------------------------
    # 3. WRITE OUTPUT FILES (Step 21)
    # ------------------------------------------------------------
    print("\n--- [PART 3] Writing Phase 14 Results Artifacts ---")
    
    # 1. phase14_prescription_reconstruction.csv
    csv_recon_path = os.path.join(RESULTS_DIR, "phase14_prescription_reconstruction.csv")
    if all_reconstructed_meds:
        pd.DataFrame(all_reconstructed_meds).to_csv(csv_recon_path, index=False)
        print(f"Saved: {csv_recon_path}")
        
    # 2. phase14_prescription_reconstruction.json
    json_recon_path = os.path.join(RESULTS_DIR, "phase14_prescription_reconstruction.json")
    out_json = {
        "failure_test_cases": failure_results,
        "image_prescriptions": image_results
    }
    with open(json_recon_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"Saved: {json_recon_path}")
    
    # 3. phase14_candidate_evidence.csv
    csv_ev_path = os.path.join(RESULTS_DIR, "phase14_candidate_evidence.csv")
    if all_candidate_evidence:
        pd.DataFrame(all_candidate_evidence).to_csv(csv_ev_path, index=False)
        print(f"Saved: {csv_ev_path}")
        
    # 4. phase14_report.txt
    txt_report_path = os.path.join(RESULTS_DIR, "phase14_report.txt")
    with open(txt_report_path, "w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write("PHASE 14 — PRESCRIPTION RECONSTRUCTION & SAFE RESOLUTION REPORT\n")
        f.write("============================================================\n\n")
        
        f.write("1. FAILURE CASE TEST RESULTS (Step 19 Verification)\n")
        f.write("------------------------------------------------------------\n")
        for res in failure_results:
            f.write(f"OCR Input   : {res['original_ocr']}\n")
            f.write(f"Status      : {res['status']}\n")
            f.write(f"Medicine    : {res['medicine']}\n")
            f.write(f"Confidence  : {res['confidence']}\n")
            f.write(f"Reason      : {res['reason']}\n")
            f.write(f"Candidates  : {res['candidates']}\n")
            f.write("-" * 50 + "\n")
            
        f.write("\n2. IMAGE PRESCRIPTION RECONSTRUCTION RESULTS (Step 20)\n")
        f.write("------------------------------------------------------------\n")
        for img_res in image_results:
            f.write(f"\nImage: {os.path.basename(img_res['source_image'])}\n")
            f.write(f"Processing Time: {img_res['processing_time']}s | Regions: {img_res['region_count']}\n")
            f.write("Medications:\n")
            for m in img_res['medications']:
                f.write(f"  Line {m['region_id']} | [{m['status']}] {m['medicine']} ({int(m['confidence']*100)}%) - Str: {m['strength']}, Freq: {m['frequency']}\n")
                f.write(f"    Raw OCR: '{m['original_ocr']}' | Reason: {m['reason']}\n")
            if img_res['other_medical_orders']:
                f.write("Other Medical Orders:\n")
                for o in img_res['other_medical_orders']:
                    f.write(f"  Order: '{o['original_ocr']}'\n")
            f.write("=" * 50 + "\n")
            
    print(f"Saved: {txt_report_path}")
    print("\nPhase 14 testing and reporting completed successfully!")

if __name__ == "__main__":
    run_phase14_tests()
