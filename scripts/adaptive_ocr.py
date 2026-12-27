import cv2
import numpy as np
import os

def generate_image_variants(img):
    """
    Generates multiple image preprocessing variants for difficult handwriting recognition.
    Returns dict of variant_name -> numpy image.
    """
    if img is None:
        return {}

    variants = {}
    # 1. Original
    variants["original"] = img.copy()

    # Convert to grayscale if BGR
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Contrast Stretched (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants["clahe"] = clahe.apply(gray)

    # 3. Sharpened
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    variants["sharpened"] = cv2.filter2D(gray, -1, kernel)

    # 4. Adaptive Thresholding (Binarized)
    variants["adaptive_thresh"] = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # 5. Denoised
    variants["denoised"] = cv2.fastNlMeansDenoising(gray, h=10)

    return variants

def select_best_adaptive_ocr_result(variant_results):
    """
    Selects the best OCR reconstruction from multiple image preprocessing variants
    based on character length, vocabulary agreement, and confidence score.
    """
    if not variant_results:
        return {"text": "", "confidence": 0.0, "best_variant": "none"}

    best_candidate = None
    best_score = -1.0

    for var_name, res in variant_results.items():
        text = res.get("text", "").strip()
        conf = res.get("confidence", 0.0)

        # Length & character quality score bonus
        len_bonus = min(1.0, len(text) / 15.0)
        has_letters = float(any(c.isalpha() for c in text))
        
        combined_score = (0.6 * conf) + (0.2 * len_bonus) + (0.2 * has_letters)

        if combined_score > best_score:
            best_score = combined_score
            best_candidate = {
                "text": text,
                "confidence": round(conf, 4),
                "best_variant": var_name,
                "score": round(combined_score, 4)
            }

    return best_candidate or {"text": "", "confidence": 0.0, "best_variant": "none"}
