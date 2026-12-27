import argparse
import json
import warnings
warnings.filterwarnings('ignore')

from region_detector import detect_regions
from ocr_pipeline import OCRPipeline
from medicine_extractor import process_extracted_medicines

def process_prescription(image_path, pipeline, debug_dir=None):
    try:
        regions, pil_crops, img = detect_regions(image_path, debug_dir=debug_dir)
    except Exception as e:
        return None, f"Error detecting regions: {e}"
        
    if not regions:
        return None, "No readable text region detected. Please upload a clearer prescription image."
        
    try:
        ocr_results = pipeline.process_regions(pil_crops)
    except Exception as e:
        return None, f"OCR Processing Error: {e}"
        
    try:
        medications = process_extracted_medicines(ocr_results)
    except Exception as e:
        return None, f"Extraction Error: {e}"
        
    raw_ocr_lines = [r["raw_ocr"] for r in ocr_results if r["raw_ocr"]]
    
    if not medications:
        status_msg = "Text detected, but medicine information could not be reliably extracted."
    else:
        status_msg = "OCR COMPLETED"
        
    result = {
        "source_image": image_path,
        "medications": medications,
        "raw_ocr": raw_ocr_lines,
        "status_message": status_msg,
        "region_count": len(regions)
    }
    return result, None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    print("Loading model...")
    pipeline = OCRPipeline()
    
    debug_dir = "debug" if args.debug else None
    
    result, err = process_prescription(args.image, pipeline, debug_dir)
    if err:
        print(f"Error: {err}")
        return
        
    print("="*60)
    print("INDIAN PRESCRIPTION OCR")
    print("="*60)
    print(f"\nIMAGE:\n{args.image}")
    print(f"\nDETECTED REGIONS:\n{result['region_count']}")
    
    print("\nMEDICATIONS:\n")
    for i, med in enumerate(result['medications'], 1):
        print(f"{i}. {med['normalized_name']}")
        print(f"   OCR: {med['ocr_name']}")
        print(f"   Dosage: {med['dosage']}")
        print(f"   Frequency: {med['frequency']}")
        print(f"   Duration: {med['duration']}\n")
        
    print("RAW OCR:")
    for l in result['raw_ocr']:
        print(l)
        
    print(f"\nSTATUS:\n{result['status_message']}")
    print("="*60)
    
if __name__ == "__main__":
    main()
