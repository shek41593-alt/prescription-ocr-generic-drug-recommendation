"""
Forensic Report & Region Analysis Script
"""
import sys
import os
import cv2
import json

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2
from phase45_region_first.region_detection.text_type_classifier import TextTypeClassifier
from phase45_region_first.models.trocr.trocr_adapter import TrOCRAdapter
from phase45_region_first.models.paddleocr.paddle_adapter import PaddleOCRAdapter

detector = LineAwareRegionDetectorV2()
classifier = TextTypeClassifier()

img_path = "test_images/prescription_03.jpg"
if os.path.exists(img_path):
    img = cv2.imread(img_path)
    schema = detector.detect_regions(img)
    print(f"Image: {img_path} ({img.shape[1]}x{img.shape[0]})")
    print(f"Total Regions Detected: {len(schema.regions)}")

    breakdown = {"HANDWRITTEN": 0, "PRINTED": 0, "MIXED": 0, "OTHER": 0}
    for idx, reg in enumerate(schema.regions):
        x1, y1, x2, y2 = reg.bbox
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            res = classifier.predict(crop)
            breakdown[res["class"]] += 1
            if idx < 15:
                print(f"Region {idx+1:02d} [{reg.bbox}]: class={res['class']} conf={res['confidence']} probs={res['probabilities']}")

    print(f"Breakdown: {breakdown}")
