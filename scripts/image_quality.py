import cv2
import numpy as np

def evaluate_image_quality(image_path_or_array):
    """
    Evaluates non-medical image quality metrics (blur, brightness, contrast).
    Returns quality status (GOOD, FAIR, POOR), metrics, and patient advice.
    """
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
    else:
        img = image_path_or_array

    if img is None:
        return {
            "status": "POOR",
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "contrast_score": 0.0,
            "advice": "Unable to load prescription image. Please select a valid photo file."
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # 1. Blur evaluation (Laplacian variance)
    blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # 2. Brightness evaluation (mean pixel intensity)
    brightness = np.mean(gray)

    # 3. Contrast evaluation (standard deviation of pixel intensity)
    contrast = np.std(gray)

    advice_points = []
    if blur_var < 50:
        advice_points.append("reduce camera blur / hold camera steady")
    if brightness < 60:
        advice_points.append("increase lighting / reduce dark shadows")
    elif brightness > 210:
        advice_points.append("reduce glare or harsh flash highlights")
    if contrast < 30:
        advice_points.append("improve document contrast against background")

    if blur_var >= 100 and 70 <= brightness <= 190 and contrast >= 40:
        status = "GOOD"
        advice = "Prescription image quality is clear and well-lit."
    elif blur_var >= 45 and 40 <= brightness <= 220 and contrast >= 25:
        status = "FAIR"
        advice = f"Image quality is fair. For best results: {', '.join(advice_points)}." if advice_points else "Fair image quality."
    else:
        status = "POOR"
        advice = f"Poor image quality detected. Please retake photo with: {', '.join(advice_points)}." if advice_points else "Poor quality photo."

    return {
        "status": status,
        "blur_score": round(float(blur_var), 2),
        "brightness_score": round(float(brightness), 2),
        "contrast_score": round(float(contrast), 2),
        "advice": advice
    }
