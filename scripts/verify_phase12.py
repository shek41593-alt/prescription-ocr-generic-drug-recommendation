import os
import sys
import json
import time

# Ensure root dir in path
sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from ocr_pipeline import OCRPipeline
from ocr_processing import process_prescription_full

TEST_IMAGES_DIR = r"E:\Trocr\test_images"
RESULTS_DIR = r"E:\Trocr\results"
os.makedirs(RESULTS_DIR, exist_ok=True)

test_images = [
    "prescription_01.jpg",
    "prescription_02.jpg",
    "prescription_03.jpg",
    "prescription_04.jpg",
    "prescription_05.jpg"
]

def main():
    print("============================================================")
    # PHASE LOG
    print("PHASE 12 — FINAL END-TO-END APPLICATION VALIDATION")
    print("============================================================")
    
    print("Loading TrOCR pipeline...")
    pipeline = OCRPipeline(model_path=r"E:\Trocr\best")
    
    report_data = {
        "validation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": r"E:\Trocr\best",
        "device": str(pipeline.device),
        "results": []
    }
    
    txt_report = []
    txt_report.append("============================================================")
    txt_report.append("PHASE 12 — END-TO-END PRESCRIPTION OCR VALIDATION REPORT")
    txt_report.append("============================================================")
    txt_report.append(f"Date: {report_data['validation_timestamp']}")
    txt_report.append(f"Device: {report_data['device']}")
    txt_report.append("------------------------------------------------------------\n")
    
    for img_name in test_images:
        img_path = os.path.join(TEST_IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"Warning: image {img_name} not found in {TEST_IMAGES_DIR}")
            continue
            
        print(f"\nProcessing {img_name}...")
        
        def progress_cb(step, label):
            print(f"  {label}")
            
        result, err = process_prescription_full(img_path, pipeline, progress_cb=progress_cb)
        
        if err:
            print(f"  Failed: {err}")
            report_data["results"].append({
                "image": img_name,
                "status": "FAILED",
                "error": err
            })
            txt_report.append(f"IMAGE: {img_name}\nSTATUS: FAILED\nERROR: {err}\n")
        else:
            print(f"  Success in {result['processing_time']} seconds!")
            print(f"  Regions: {result['region_count']}, Medications found: {len(result['medications'])}")
            
            report_data["results"].append({
                "image": img_name,
                "status": "SUCCESS",
                "processing_time": result["processing_time"],
                "region_count": result["region_count"],
                "medications": result["medications"],
                "context_regions_count": len(result["context_regions"]),
                "warnings_present": result["warnings_present"]
            })
            
            txt_report.append(f"IMAGE: {img_name}")
            txt_report.append(f"STATUS: SUCCESS")
            txt_report.append(f"Processing time: {result['processing_time']} sec")
            txt_report.append(f"Regions detected: {result['region_count']}")
            txt_report.append("Medications:")
            
            for idx, m in enumerate(result["medications"], 1):
                txt_report.append(f"  {idx}. Medicine: {m['medicine']}")
                txt_report.append(f"     Confidence: {int(m['confidence']*100)}% ({m['status']})")
                txt_report.append(f"     Strength: {m['strength']}")
                txt_report.append(f"     Dosage: {m['dosage']}")
                txt_report.append(f"     Frequency: {m['frequency']}")
                txt_report.append(f"     Duration: {m['duration']}")
                txt_report.append(f"     Quantity: {m['quantity']}")
                txt_report.append(f"     Original OCR: {m['original_ocr']}")
            txt_report.append("------------------------------------------------------------\n")
            
    # Save results
    json_path = os.path.join(RESULTS_DIR, "phase12_demo_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)
        
    txt_path = os.path.join(RESULTS_DIR, "phase12_demo_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_report))
        
    print("\nValidation complete!")
    print(f"JSON report written to: {json_path}")
    print(f"Text report written to: {txt_path}")

if __name__ == "__main__":
    main()
