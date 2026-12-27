import cv2
import numpy as np

def generate_adaptive_crops(image_np):
    """
    Generates multi-crop variations (padded, enlarged, contrast-enhanced, sharpened)
    for difficult handwritten text regions.
    """
    if image_np is None or image_np.size == 0:
        return []

    crops = [("original", image_np)]

    try:
        # 1. Grayscale & Contrast-enhanced
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_np

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(gray)
        if len(image_np.shape) == 3:
            contrast_bgr = cv2.cvtColor(contrast_enhanced, cv2.COLOR_GRAY2BGR)
        else:
            contrast_bgr = contrast_enhanced
        crops.append(("contrast_enhanced", contrast_bgr))

        # 2. Sharpened
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(image_np, -1, kernel)
        crops.append(("sharpened", sharpened))

        # 3. Enlarged (2x)
        enlarged = cv2.resize(image_np, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        crops.append(("enlarged", enlarged))
    except Exception:
        pass

    return crops

def trigger_adaptive_reread(ocr_text, conf, trocr_text, paddle_text):
    """
    Determines if adaptive multi-crop re-reading is required based on confidence and agreement.
    """
    if conf < 0.85:
        return True
    if trocr_text and paddle_text and trocr_text.strip().lower() != paddle_text.strip().lower():
        return True
    return False
