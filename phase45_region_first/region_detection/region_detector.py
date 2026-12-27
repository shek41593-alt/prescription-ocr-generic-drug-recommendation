"""
Region & Line Detection Engine (OpenCV + Fallback / Heuristics)
Detects Handwritten vs Printed regions and extracts Line / Word Crops while preserving coordinate provenance.
"""
import os
import cv2
import numpy as np
from typing import List, Dict, Tuple
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation

class RegionDetector:
    def __init__(self, min_area: int = 500):
        self.min_area = min_area

    def detect_regions(self, image_path: str, doc_id: str = "doc") -> DocumentRegionSchema:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Unable to read image {image_path}")

        h, w, _ = img.shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Contrast enhancement & adaptive binarization for text detection
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 15, 8)

        # Morphological line & block grouping
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        schema = DocumentRegionSchema(
            image_id=doc_id,
            image_path=image_path,
            width=w,
            height=h
        )

        reg_idx = 0
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < self.min_area:
                continue

            # Basic heuristic: Aspect ratio & stroke density to classify handwritten vs printed
            crop_gray = gray[y:y+bh, x:x+bw]
            std_dev = float(np.std(crop_gray))
            
            # High variance + irregular strokes usually indicates handwritten text in prescriptions
            reg_type = "HANDWRITTEN" if std_dev > 45.0 else "PRINTED"

            region = RegionAnnotation(
                region_id=f"{doc_id}_r{reg_idx:03d}",
                bbox=[x, y, x + bw, y + bh],
                region_type=reg_type,
                text_type="LINE",
                confidence=0.85
            )
            schema.regions.append(region)
            reg_idx += 1

        return schema

def crop_region_with_provenance(image_path: str, region: RegionAnnotation, output_dir: str) -> Dict:
    img = cv2.imread(image_path)
    x1, y1, x2, y2 = region.bbox
    crop = img[y1:y2, x1:x2]
    
    os.makedirs(output_dir, exist_ok=True)
    crop_filename = f"{region.region_id}.png"
    crop_path = os.path.join(output_dir, crop_filename)
    cv2.imwrite(crop_path, crop)

    return {
        "crop_path": crop_path,
        "region_id": region.region_id,
        "parent_image_path": image_path,
        "bbox": region.bbox,
        "region_type": region.region_type
    }
