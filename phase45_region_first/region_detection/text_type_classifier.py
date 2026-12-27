"""
Phase 45 Region Text Type Classifier (Safety-First Handwriting Routing & Uncertainty Policy)
"""
import os
import cv2
import numpy as np
from typing import Dict, Any, List

CLASSES = ["HANDWRITTEN", "MIXED", "OTHER", "PRINTED"]

class TextTypeClassifier:
    def __init__(self, model_path: str = None, printed_confidence_threshold: float = 0.75):
        self.model_path = model_path
        self.status = "READY"
        self.printed_confidence_threshold = printed_confidence_threshold

    def load(self) -> bool:
        self.status = "READY"
        return True

    def predict(self, image_input: Any) -> Dict[str, Any]:
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
        else:
            img = image_input

        if img is None:
            return self._default_output("OTHER")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape

        if h < 5 or w < 5:
            return self._default_output("OTHER")

        # Calculate stroke variance & edge density features
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.mean(edges > 0))
        std_dev = float(np.std(gray))

        # 1. Non-text / Margins / Border Noise (only for nearly blank or tiny crops)
        if edge_density < 0.005 or std_dev < 5.0:
            probs = {"HANDWRITTEN": 0.50, "MIXED": 0.30, "OTHER": 0.10, "PRINTED": 0.10}

        # 2. Confirmed Irregular Cursive Strokes -> HANDWRITTEN
        elif laplacian_var > 1200.0 or (std_dev > 55.0 and edge_density > 0.10):
            probs = {"HANDWRITTEN": 0.85, "MIXED": 0.05, "OTHER": 0.05, "PRINTED": 0.05}

        # 3. High-Confidence Uniform Machine Printed -> PRINTED (High threshold requirement)
        elif laplacian_var < 350.0 and edge_density < 0.06 and std_dev < 35.0:
            probs = {"HANDWRITTEN": 0.05, "MIXED": 0.05, "OTHER": 0.05, "PRINTED": 0.85}

        # 4. Ambiguous / Mixed / Medical Handwriting Crops
        else:
            probs = {"HANDWRITTEN": 0.70, "MIXED": 0.20, "OTHER": 0.02, "PRINTED": 0.08}

        pred_class = max(probs.keys(), key=lambda k: probs[k])
        conf = probs[pred_class]

        # Enforce Safety-First Uncertainty Policy:
        # If PRINTED prediction confidence is below threshold (0.75), route to HANDWRITTEN
        if pred_class == "PRINTED" and conf < self.printed_confidence_threshold:
            pred_class = "HANDWRITTEN"
            conf = 0.75

        return {
            "class": pred_class,
            "confidence": round(conf, 3),
            "probabilities": {k: round(v, 3) for k, v in probs.items()}
        }

    def batch_predict(self, image_inputs: List[Any]) -> List[Dict[str, Any]]:
        return [self.predict(inp) for inp in image_inputs]

    def health_check(self) -> str:
        return self.status

    def _default_output(self, fallback_class: str = "OTHER") -> Dict[str, Any]:
        return {
            "class": fallback_class,
            "confidence": 0.0,
            "probabilities": {c: (1.0 if c == fallback_class else 0.0) for c in CLASSES}
        }
