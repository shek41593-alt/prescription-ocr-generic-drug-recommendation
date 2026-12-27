import numpy as np
import cv2

class FieldCropper:
    @staticmethod
    def generate_crop_variants(image_np, bbox):
        """
        Generates 6 visual crop variants for field-specific visual verification.
        """
        if image_np is None:
            # Fallback mock crop dictionary if raw image array is not loaded
            dummy_crop = np.zeros((60, 200, 3), dtype=np.uint8)
            return {
                "original": dummy_crop,
                "2x": dummy_crop,
                "3x": dummy_crop,
                "contrast": dummy_crop,
                "grayscale": dummy_crop,
                "sharpened": dummy_crop
            }

        x1, y1, x2, y2 = bbox
        crop = image_np[y1:y2, x1:x2]

        crop_2x = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        crop_3x = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        contrast = cv2.convertScaleAbs(crop, alpha=1.5, beta=10)

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(crop, -1, kernel)

        return {
            "original": crop,
            "2x": crop_2x,
            "3x": crop_3x,
            "contrast": contrast,
            "grayscale": gray_bgr,
            "sharpened": sharpened
        }
