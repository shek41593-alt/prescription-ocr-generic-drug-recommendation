"""
Real Gemini API Integration Verification Script for Phase 54 Pipeline
Processes prescription image through TrOCR + PaddleOCR + Gemini Context Analyzer + 253k KB Retrieval.
"""
import sys
import os
import json
import time

sys.path.insert(0, "e:/Trocr")

from backend.app.services.gemini_prescription_analyzer import GeminiPrescriptionAnalyzer
from phase45_region_first.application.pipeline import PrescriptionPipeline

def run_verification():
    print("=" * 70)
    print("PHASE 54 REAL GEMINI API INTEGRATION VERIFICATION")
    print("=" * 70)

    # 1. Key Loading Check (Masked)
    analyzer = GeminiPrescriptionAnalyzer()
    key_available = analyzer.is_available()
    masked_key = (analyzer.api_key[:4] + "..." + analyzer.api_key[-4:]) if analyzer.api_key else "NONE"
    print(f"1. GEMINI_API_KEY Loaded: {key_available} (Masked: {masked_key})")
    print(f"   Configured Model: {analyzer.model_name}")

    # 2. Minimal Live API Connection Request
    print("\n2. Executing Minimal Live Gemini API Request...")
    t0 = time.time()
    api_test_res = analyzer.analyze_prescription_lines([
        {"line_id": "test_01", "text": "Tab Augmentin 625 mg 1-0-1 after food"}
    ])
    lat_ms = round((time.time() - t0) * 1000, 2)
    print(f"   API Request Status: {api_test_res.get('status')}")
    print(f"   API Response Time: {lat_ms} ms")
    if api_test_res.get("status") == "SUCCESS":
        print(f"   Gemini Response Count: {len(api_test_res.get('analyses', []))}")
        if api_test_res.get("analyses"):
            print(f"   Sample Gemini Output: {api_test_res['analyses'][0].get('suggested_interpretation')}")

    # 3. Process Real Prescription Image
    test_img_path = "test_images/prescription_01.jpg"
    if not os.path.exists(test_img_path):
        test_img_path = "test_images/prescription_05.jpg"

    print(f"\n3. Processing Real Image through Pipeline: '{test_img_path}'...")
    pipeline = PrescriptionPipeline()
    t_start = time.time()
    rx_result = pipeline.process_prescription(image_path=test_img_path)
    total_time = round(time.time() - t_start, 2)

    print(f"   Pipeline Execution Status: {rx_result.get('status')}")
    print(f"   Total Pipeline Latency: {total_time} s")

    # 4. Detailed Stage Separation Output
    print("\n4. Stage-by-Stage Evidence & Classification Audit:")
    print("-" * 70)

    medicines = rx_result.get("medicines", [])
    for idx, med in enumerate(medicines, 1):
        print(f"\n--- ITEM #{idx} ---")
        print(f"  [Original Raw OCR]:         {med.get('raw_ocr')}")
        print(f"  [Fused OCR Text]:          {med.get('normalized_ocr')}")
        print(f"  [Line Classification]:     {med.get('line_category')}")
        
        # Gemini Suggestion
        gem_sug = med.get("gemini_suggestion")
        if gem_sug:
            print(f"  [Gemini AI Category]:      {gem_sug.get('category')}")
            print(f"  [Gemini Suggested Text]:   {gem_sug.get('suggested_interpretation')}")
            print(f"  [Gemini Reasoning]:        {gem_sug.get('reasoning')}")
        else:
            print("  [Gemini AI Category]:      N/A (Fallback mode)")

        # Database Candidate
        print(f"  [253k DB Candidate Match]: {med.get('matched_brand')} ({med.get('matched_generic')})")
        print(f"  [Preserved Strength/Unit]: {med.get('strength')}")

        # Safety Decision
        print(f"  [Safety Gate Decision]:    {med.get('safety_decision')}")
        print(f"  [Human Review Required]:   {med.get('review_required')}")
        print(f"  [Decision Reason]:         {med.get('reason')}")

    print("\n5. Categorized Section Breakdown:")
    print(f"   Patient Metadata:         {rx_result.get('patient_info')}")
    print(f"   Prescriber Info:          {rx_result.get('clinic_name')}")
    print(f"   Symptoms / Clinical Notes: {len(rx_result.get('symptoms_notes', []))} items")
    print(f"   Non-Medication Advice:    {len(rx_result.get('non_med_advice', []))} items")
    print(f"   Other Orders:             {len(rx_result.get('other_orders', []))} items")

    print("=" * 70)

if __name__ == "__main__":
    run_verification()
