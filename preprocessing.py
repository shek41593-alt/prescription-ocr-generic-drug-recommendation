import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

def load_and_preprocess_image(image_path):
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    return img

def aspect_padding(image: Image.Image, size=384) -> Image.Image:
    img = image.convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    delta_w = size - img.width
    delta_h = size - img.height
    padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
    return ImageOps.expand(img, padding, fill="white")

def generate_region_preprocessing_variants(pil_crop):
    """
    Generates multi-pass preprocessing variants for a line region crop:
    1. Original (crop_orig)
    2. Contrast Enhanced (crop_contrast)
    3. Grayscale Denoised (crop_denoised)
    4. Adaptive Threshold / Binarized (crop_bin)
    5. Sharpened (crop_sharp)
    """
    crop_rgb = pil_crop.convert("RGB")
    
    # 1. Original
    var_orig = crop_rgb.copy()
    
    # 2. Contrast enhanced
    enhancer = ImageEnhance.Contrast(crop_rgb)
    var_contrast = enhancer.enhance(1.7)
    
    # 3. Grayscale denoised
    np_img = np.array(crop_rgb.convert("L"))
    np_denoised = cv2.fastNlMeansDenoising(np_img, None, h=7, templateWindowSize=7, searchWindowSize=21)
    var_denoised = Image.fromarray(np_denoised).convert("RGB")
    
    # 4. Adaptive thresholding
    _, np_bin = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    var_bin = Image.fromarray(np_bin).convert("RGB")
    
    # 5. Sharpened
    var_sharp = crop_rgb.filter(ImageFilter.SHARPEN)
    
    return {
        "original": var_orig,
        "contrast": var_contrast,
        "denoised": var_denoised,
        "binarized": var_bin,
        "sharpened": var_sharp
    }
