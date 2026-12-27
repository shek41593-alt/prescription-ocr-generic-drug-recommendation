import os
from prescription_ocr import process_prescription
from ocr_pipeline import OCRPipeline

def test_all():
    images = ["test_images/prescription_01.jpg", 
              "test_images/prescription_02.jpg", 
              "test_images/prescription_03.jpg", 
              "test_images/prescription_04.jpg", 
              "test_images/prescription_05.jpg"]
    
    print("Loading pipeline...")
    pipeline = OCRPipeline()
    print("Pipeline loaded. Processing images...\n")
    
    for img_path in images:
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue
            
        print(f"Testing: {img_path}")
        result, err = process_prescription(img_path, pipeline)
        if err:
            print(f"Error: {err}\n")
            continue
            
        for med in result['medications']:
            print(f" - {med['normalized_name']} (Raw: {med['ocr_name']}, Dose: {med['dosage']}, Freq: {med['frequency']}, Dur: {med['duration']})")
        print("\n")

if __name__ == "__main__":
    test_all()
