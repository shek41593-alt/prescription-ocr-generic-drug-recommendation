import os
import cv2
import numpy as np
from PIL import Image

def validate_image(image_path):
    if not os.path.exists(image_path):
        return False, "IMAGE_PATH_NOT_FOUND", None
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            w, h = img.size
            mode = img.mode
        return True, "VALID", {"width": w, "height": h, "mode": mode, "file_size": os.path.getsize(image_path)}
    except Exception as e:
        return False, f"CORRUPT_IMAGE: {str(e)}", None

def normalize_image(image_path):
    is_valid, status_msg, metadata = validate_image(image_path)
    if not is_valid:
        return None, status_msg
    
    try:
        # Load via OpenCV for quality & pre-processing
        cv_img = cv2.imread(image_path)
        if cv_img is None:
            return None, "OPENCV_READ_FAILED"
        
        # Assess quality
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        quality_status = "GOOD" if laplacian_var > 100 else "BLURRY"
        
        metadata["laplacian_variance"] = float(laplacian_var)
        metadata["quality_status"] = quality_status
        
        return cv_img, metadata
    except Exception as e:
        return None, f"PREPROCESSING_ERROR: {str(e)}"
