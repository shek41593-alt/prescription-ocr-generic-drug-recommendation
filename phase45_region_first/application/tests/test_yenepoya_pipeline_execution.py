"""
Yenepoya Real Prescription Test & Detailed Debug Report Exporter
"""
import sys
import os
import json
import time

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline

pipeline = PrescriptionPipeline()

img_path = "test_images/prescription_03.jpg"
out_file = "debug_yenepoya_results.txt"

lines_out = []
def log(msg):
    print(msg)
    lines_out.append(msg)

if os.path.exists(img_path):
    log("========================================================")
    log(f"RUNNING YENEPOYA REAL PRESCRIPTION TEST: {img_path}")
    log("========================================================\n")

    t0 = time.time()
    res = pipeline.process_prescription(image_path=img_path)
    total_s = round(time.time() - t0, 3)

    log("--- 1. REGION ROUTING & CLASSIFICATION SUMMARY ---")
    log(f"Case ID: {res['case_id']}")
    log(f"Run ID: {res['pipeline_run_id']}")
    log(f"Total Regions Detected: {res['region_results']['total_regions_detected']}")
    log(f"Breakdown: {res['region_results']['breakdown']}")
    log(f"TrOCR Processed: {res['region_results']['trocr_regions_processed']}")
    log(f"Paddle Processed: {res['region_results']['paddle_regions_processed']}")
    log(f"Skipped Other: {res['region_results']['skipped_other_regions']}")

    log("\n--- 2. DETECTED REGIONS DEBUG TABLE ---")
    for r in res['region_results']['regions']:
        if not r.get('skipped'):
            log(f"Region {r['region_id']} | BBox: {r['bbox']} | Class: {r['region_type']} | TrOCR: '{r['trocr_text']}' | Paddle: '{r['paddle_text']}' | Fused: '{r['fused_text']}'")

    log("\n--- 3. PER-MEDICINE LINE EXTRACTION & TOP-5 RETRIEVAL ---")
    ext_meds = res.get('extracted_medicines', [])
    log(f"Extracted Medicine Lines Count: {len(ext_meds)}")

    for med in ext_meds:
        log(f"\nMEDICINE {med['medicine_index']}")
        log(f"  Line ID: {med['line_id']}")
        log(f"  Routing Class: {med['routing_class']}")
        log(f"  OCR Output: '{med['fused_text']}'")
        log("  Top-5 Retrieval Candidates:")
        candidates = med.get('top_5_candidates', [])
        if candidates:
            for idx, c in enumerate(candidates, 1):
                log(f"    {idx}. Brand: {c.get('brand_name')} | Generic: {c.get('generic_name')} | Score: {c.get('match_score')}")
        else:
            log("    (No database match found)")

        sub = med.get('substitution_evaluation', {})
        log(f"  Substitution Decision: {sub.get('substitution_status')} | Reason: {sub.get('reason')}")

with open(out_file, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out))
print(f"Results written to {out_file}")
