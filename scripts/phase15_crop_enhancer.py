import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance

DEBUG_DIR = r"E:\Trocr\debug\phase15"
DIR_LINE = os.path.join(DEBUG_DIR, "line_crops")
DIR_ENH = os.path.join(DEBUG_DIR, "enhanced_crops")
DIR_BIN = os.path.join(DEBUG_DIR, "binarized_crops")
DIR_VIS = os.path.join(DEBUG_DIR, "consensus_visualizations")

for d in [DIR_LINE, DIR_ENH, DIR_BIN, DIR_VIS]:
    os.makedirs(d, exist_ok=True)

def generate_multi_pass_crops(pil_crop, line_id=1, prefix="line"):
    """
    Creates Crop A (original), Crop B (contrast-enhanced), Crop C (binarized).
    Saves debug crops to debug/phase15/ subdirectories.
    """
    # 1. Original (Crop A)
    crop_a = pil_crop.copy()
    crop_a_path = os.path.join(DIR_LINE, f"{prefix}_{line_id}_orig.png")
    try:
        crop_a.save(crop_a_path)
    except Exception:
        pass
        
    # 2. Contrast-enhanced (Crop B)
    enhancer = ImageEnhance.Contrast(crop_a)
    crop_b = enhancer.enhance(1.8)
    crop_b_path = os.path.join(DIR_ENH, f"{prefix}_{line_id}_enh.png")
    try:
        crop_b.save(crop_b_path)
    except Exception:
        pass
        
    # 3. Grayscale/Binarized (Crop C)
    np_img = np.array(crop_a.convert("L"))
    _, bin_img = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    crop_c = Image.fromarray(bin_img)
    crop_c_path = os.path.join(DIR_BIN, f"{prefix}_{line_id}_bin.png")
    try:
        crop_c.save(crop_c_path)
    except Exception:
        pass
        
    return {
        "crop_a": crop_a,
        "crop_b": crop_b,
        "crop_c": crop_c,
        "paths": {
            "orig": crop_a_path,
            "enh": crop_b_path,
            "bin": crop_c_path
        }
    }
