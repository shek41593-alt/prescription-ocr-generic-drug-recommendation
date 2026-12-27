"""
Second-Stage Mixed Region Sub-segmentation Pipeline
Decomposes MIXED regions into distinct sub-crops or flags MIXED_REVIEW_REQUIRED.
"""
import cv2
import numpy as np
from typing import List, Dict, Any

class MixedRegionProcessor:
    def __init__(self, min_subregion_area: int = 200):
        self.min_subregion_area = min_subregion_area

    def process_mixed_region(self, crop_path: str) -> Dict[str, Any]:
        img = cv2.imread(crop_path)
        if img is None:
            return {"status": "MIXED_REVIEW_REQUIRED", "subregions": []}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Horizontal projection profile to separate lines/sub-blocks
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        subregions = []
        for idx, cnt in enumerate(contours):
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh >= self.min_subregion_area and bw < w * 0.95:
                # Basic stroke variance check for subregion
                sub_gray = gray[y:y+bh, x:x+bw]
                sub_std = float(np.std(sub_gray))
                sub_type = "HANDWRITTEN" if sub_std > 42.0 else "PRINTED"

                subregions.append({
                    "subregion_id": f"sub_{idx:02d}",
                    "bbox": [x, y, x + bw, y + bh],
                    "predicted_type": sub_type
                })

        if len(subregions) >= 2:
            return {
                "status": "SEGMENTED",
                "subregions": subregions
            }
        else:
            return {
                "status": "MIXED_REVIEW_REQUIRED",
                "subregions": []
            }
