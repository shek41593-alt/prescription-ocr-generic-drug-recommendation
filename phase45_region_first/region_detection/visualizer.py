"""
Visualizer module for Bounding Box Annotations with color-coded categories:
RED = printed region
GREEN = handwritten region
BLUE = medicine region
YELLOW = dosage/frequency/duration
PURPLE = uncertain region
"""
import os
import cv2
from typing import Union
from phase45_region_first.region_detection.schema import DocumentRegionSchema

COLOR_MAP = {
    "PRINTED": (0, 0, 255),       # RED (BGR)
    "HANDWRITTEN": (0, 255, 0),   # GREEN (BGR)
    "MEDICINE": (255, 0, 0),      # BLUE (BGR)
    "DOSAGE": (0, 255, 255),      # YELLOW (BGR)
    "FREQUENCY": (0, 255, 255),   # YELLOW (BGR)
    "DURATION": (0, 255, 255),    # YELLOW (BGR)
    "UNKNOWN": (128, 0, 128),     # PURPLE (BGR)
    "OTHER": (128, 0, 128)        # PURPLE (BGR)
}

def draw_region_overlay(image_path: str, doc_schema: DocumentRegionSchema, output_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
        
    for r in doc_schema.regions:
        x1, y1, x2, y2 = r.bbox
        c_type = r.region_type if r.region_type in COLOR_MAP else "UNKNOWN"
        color = COLOR_MAP[c_type]
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{r.region_type}:{r.region_id}"
        cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)
    return output_path
