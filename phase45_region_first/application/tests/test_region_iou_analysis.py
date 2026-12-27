"""
Region IoU Overlap & Deduplication Analysis for prescription_03.jpg
"""
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2

detector = LineAwareRegionDetectorV2()
img_path = "test_images/prescription_03.jpg"

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou, interArea, boxAArea, boxBArea

if os.path.exists(img_path):
    img = cv2.imread(img_path)
    schema = detector.detect_regions(img)
    regions = schema.regions
    print(f"Total Raw Regions Detected: {len(regions)}")

    duplicates = 0
    overlaps = 0
    nested = 0
    small_regions = 0

    for i in range(len(regions)):
        bA = regions[i].bbox
        wA = bA[2] - bA[0]
        hA = bA[3] - bA[1]

        if wA < 20 or hA < 10:
            small_regions += 1

        for j in range(i + 1, len(regions)):
            bB = regions[j].bbox
            iou, inter, areaA, areaB = compute_iou(bA, bB)
            
            if iou > 0.99:
                duplicates += 1
            elif iou > 0.40:
                overlaps += 1
            if inter == areaA or inter == areaB:
                nested += 1

    print(f"Small Regions (<20x10): {small_regions}")
    print(f"Exact Duplicate Pairs (IoU > 0.99): {duplicates}")
    print(f"Overlapping Pairs (IoU > 0.40): {overlaps}")
    print(f"Nested Region Pairs: {nested}")
