"""
Test Spatial Line Merging on prescription_03.jpg
"""
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, "e:/Trocr")

def merge_line_boxes(boxes, max_h_dist=45, min_v_overlap=0.5):
    if not boxes:
        return []
    
    # Sort boxes by top y, then left x
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged = []
    
    curr = list(boxes[0])
    for next_b in boxes[1:]:
        cx1, cy1, cx2, cy2 = curr
        nx1, ny1, nx2, ny2 = next_b

        # Calculate vertical overlap
        v_inter = max(0, min(cy2, ny2) - max(cy1, ny1))
        min_h = min(cy2 - cy1, ny2 - ny1)
        v_ratio = v_inter / float(min_h + 1e-6)

        # Calculate horizontal distance
        h_dist = nx1 - cx2

        if v_ratio >= min_v_overlap and h_dist <= max_h_dist:
            # Merge boxes
            curr = [min(cx1, nx1), min(cy1, ny1), max(cx2, nx2), max(cy2, ny2)]
        else:
            merged.append(curr)
            curr = list(next_b)
    merged.append(curr)
    return merged

img_path = "test_images/prescription_03.jpg"
if os.path.exists(img_path):
    img = cv2.imread(img_path)
    from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2
    detector = LineAwareRegionDetectorV2()
    schema = detector.detect_regions(img)
    raw_boxes = [r.bbox for r in schema.regions]
    merged_boxes = merge_line_boxes(raw_boxes)

    print(f"Raw Bounding Boxes Count: {len(raw_boxes)}")
    print(f"Merged Line Bounding Boxes Count: {len(merged_boxes)}")

    for idx, b in enumerate(merged_boxes, 1):
        w = b[2] - b[0]
        h = b[3] - b[1]
        print(f"Merged Line {idx:02d} [{b}]: width={w}, height={h}")
