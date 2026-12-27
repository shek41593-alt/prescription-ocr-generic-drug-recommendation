import cv2
import numpy as np

def detect_handwriting_regions(cv_img):
    if cv_img is None:
        return {
            "handwriting_detected": "UNKNOWN",
            "handwriting_regions": [],
            "confidence": 0.0,
            "status": "INVALID_IMAGE"
        }

    try:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        # Morphological gradient to isolate text edge density
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        
        # Threshold
        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Connect text regions horizontally
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        h_img, w_img = cv_img.shape[:2]
        
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Filter tiny noise
            if w > 20 and h > 10 and (w * h) > 300:
                regions.append({
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "confidence": 0.75,
                    "region_type": "HANDWRITTEN_CANDIDATE"
                })

        detected = True if len(regions) > 0 else False

        return {
            "handwriting_detected": detected,
            "handwriting_regions": regions,
            "confidence": 0.80 if detected else 0.0,
            "status": "SUCCESS"
        }
    except Exception as e:
        return {
            "handwriting_detected": "UNKNOWN",
            "handwriting_regions": [],
            "confidence": 0.0,
            "status": f"DETECTION_ERROR: {str(e)}"
        }
