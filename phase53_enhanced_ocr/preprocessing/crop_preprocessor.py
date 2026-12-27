"""
Phase 53 Crop Preprocessor: High-Fidelity Image Enhancement for OCR Line Crops
Applies CLAHE, bilateral filtering, sharpening, and aspect-ratio padding to preserve handwriting details.
"""
import cv2
import numpy as np

class CropPreprocessor:
    def __init__(self, clip_limit: float = 2.0, tile_size: int = 8, padding_px: int = 12):
        self.clip_limit = clip_limit
        self.tile_size = tile_size
        self.padding_px = padding_px
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))

    def enhance_crop(self, crop_img: np.ndarray, target_height: int = 96) -> np.ndarray:
        """
        Enhances contrast, removes paper texture noise, adds white border padding,
        and resizes preserving aspect ratio.
        """
        if crop_img is None or crop_img.size == 0:
            return crop_img

        # 1. Convert to grayscale for contrast processing
        if len(crop_img.shape) == 3:
            gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop_img.copy()

        # 2. Apply Bilateral Filtering to smooth paper grain while retaining stroke edges
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

        # 3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        enhanced = self.clahe.apply(denoised)

        # 4. Apply subtle stroke sharpening
        sharpen_kernel = np.array([[0, -0.4, 0], [-0.4, 2.6, -0.4], [0, -0.4, 0]], dtype=np.float32)
        sharpened = cv2.filter2D(enhanced, -1, sharpen_kernel)

        # 5. Add white border padding to protect ascenders/descenders
        padded = cv2.copyMakeBorder(
            sharpened, 
            top=self.padding_px, 
            bottom=self.padding_px, 
            left=self.padding_px, 
            right=self.padding_px, 
            borderType=cv2.BORDER_CONSTANT, 
            value=[255, 255, 255]
        )

        # 6. Resize preserving aspect ratio
        ph, pw = padded.shape[:2]
        if ph > 0 and pw > 0:
            new_w = max(32, int(pw * (target_height / float(ph))))
            resized = cv2.resize(padded, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
        else:
            resized = padded

        # 7. Convert back to RGB for downstream model processors
        rgb_out = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        return rgb_out
