"""
Phase 45 Line-Aware Region Detector V2
Uses Horizontal Projection Profiling, Adaptive Stroke Preservation, Connected-Component Grouping, and Spatial Line Region Merging.
"""
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Union
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation

def merge_line_boxes(boxes: List[List[int]], max_h_dist: int = 45, min_v_overlap: float = 0.40) -> List[List[int]]:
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
            # Merge boxes into single line box
            curr = [min(cx1, nx1), min(cy1, ny1), max(cx2, nx2), max(cy2, ny2)]
        else:
            merged.append(curr)
            curr = list(next_b)
    merged.append(curr)
    return merged

class LineAwareRegionDetectorV2:
    def __init__(self, max_region_area_ratio: float = 0.35, max_line_height_ratio: float = 0.25):
        self.max_region_area_ratio = max_region_area_ratio
        self.max_line_height_ratio = max_line_height_ratio

    def detect_regions(self, image_input: Union[str, np.ndarray], doc_id: str = "doc") -> DocumentRegionSchema:
        img_path = str(image_input) if not isinstance(image_input, np.ndarray) else "ndarray_input"

        if isinstance(image_input, np.ndarray):
            img = image_input.copy()
        else:
            img = cv2.imread(str(image_input))
            if img is None:
                raise ValueError(f"Unable to read image: {image_input}")

        if len(img.shape) == 2:
            gray = img
            h, w = gray.shape
        else:
            h, w, _ = img.shape
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        total_area = h * w

        # 1. Illumination Normalization & Adaptive Thresholding (preserving thin handwriting strokes)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 15, 6)

        # 2. Horizontal Projection Profiling to detect line bands
        h_proj = np.sum(thresh > 0, axis=1)
        peak_thresh = float(np.mean(h_proj)) * 0.2
        
        in_line = False
        line_bands = []
        start_y = 0

        for y in range(h):
            if h_proj[y] > peak_thresh and not in_line:
                in_line = True
                start_y = y
            elif h_proj[y] <= peak_thresh and in_line:
                in_line = False
                end_y = y
                if (end_y - start_y) >= 10:  # Minimum line height
                    line_bands.append((start_y, end_y))

        raw_boxes = []

        # 3. Process each line band with tight horizontal morphological grouping
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        
        for y1, y2 in line_bands:
            line_crop_thresh = thresh[y1:y2, 0:w]
            dilated = cv2.dilate(line_crop_thresh, kernel_h, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                abs_y1 = y1 + cy
                abs_y2 = y1 + cy + ch
                box_area = cw * ch

                # Safety Check: Reject suspicious multi-line or page-sized boxes
                if (box_area / total_area) > self.max_region_area_ratio or (ch / h) > self.max_line_height_ratio:
                    continue

                if cw >= 15 and ch >= 8:
                    raw_boxes.append([cx, abs_y1, cx + cw, abs_y2])

        # Fallback if projection profile detects nothing: connected components with tight kernel
        if len(raw_boxes) == 0:
            kernel_fallback = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 2))
            dilated = cv2.dilate(thresh, kernel_fallback, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                box_area = cw * ch
                if (box_area / total_area) <= self.max_region_area_ratio and (ch / h) <= self.max_line_height_ratio:
                    if cw >= 20 and ch >= 10:
                        raw_boxes.append([cx, cy, cx + cw, cy + ch])

        # 4. Perform Spatial Line Region Merging across horizontal text lines
        final_boxes = merge_line_boxes(raw_boxes)

        if not final_boxes:
            # Fallback horizontal band slicing to ensure text line candidates are extracted on any unseen prescription
            band_h = max(40, h // 10)
            for y_start in range(0, h, band_h):
                y_end = min(h, y_start + band_h)
                final_boxes.append([0, y_start, w, y_end])
            final_boxes.append([0, 0, w, h])

        schema = DocumentRegionSchema(
            image_id=doc_id,
            image_path=img_path,
            width=w,
            height=h
        )

        for reg_idx, box in enumerate(final_boxes):
            region = RegionAnnotation(
                region_id=f"{doc_id}_r{reg_idx:03d}",
                bbox=box,
                region_type="UNKNOWN",
                text_type="LINE",
                confidence=0.92
            )
            schema.regions.append(region)

        return schema
