"""
Roboflow & Standard Annotation Converter to Unified Schema
"""
import os
import json
import glob
from typing import List
from PIL import Image
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation

CLASS_MAPPING = {
    "handwritten": "HANDWRITTEN",
    "printed": "PRINTED",
    "medicine": "MEDICINE",
    "header": "HOSPITAL_INFO",
    "doctor": "DOCTOR_INFO",
    "patient": "PATIENT_INFO",
    "signature": "SIGNATURE",
    "rx": "OTHER"
}

def convert_yolo_to_unified(img_path: str, label_path: str, source_dataset: str = "Roboflow_Prescriptions") -> DocumentRegionSchema:
    with Image.open(img_path) as img:
        w, h = img.size
    
    img_id = os.path.splitext(os.path.basename(img_path))[0]
    doc_schema = DocumentRegionSchema(
        image_id=img_id,
        image_path=img_path,
        width=w,
        height=h
    )
    
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            lines = f.readlines()
            
        for idx, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                cx, cy, nw, nh = map(float, parts[1:5])
                
                # Convert normalized center x, y, width, height to x1, y1, x2, y2
                x1 = int((cx - nw / 2) * w)
                y1 = int((cy - nh / 2) * h)
                x2 = int((cx + nw / 2) * w)
                y2 = int((cy + nh / 2) * h)
                
                reg_type = "HANDWRITTEN" if cls_id == 0 else "PRINTED"
                
                region = RegionAnnotation(
                    region_id=f"{img_id}_r{idx:03d}",
                    bbox=[max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
                    region_type=reg_type,
                    text_type="LINE",
                    source_dataset=source_dataset,
                    confidence=1.0
                )
                doc_schema.regions.append(region)
                
    return doc_schema
