"""
Phase 45 ResNet-18 Trained Text Type Classifier Backend Adapter
Supported backends: 'resnet' (default trained model), 'heuristic' (fallback)
"""
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
from typing import Dict, Any, List

CLASSES = ["HANDWRITTEN", "MIXED", "OTHER", "PRINTED"]

class ResNetTextTypeClassifier:
    def __init__(self, model_path: str = "phase45_region_first/classifier_training/best_model.pt", confidence_threshold: float = 0.70):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.status = "BLOCKED"
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            self.status = "BLOCKED"
            return False

        try:
            self.model = models.resnet18()
            self.model.fc = nn.Linear(self.model.fc.in_features, 4)
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model = self.model.to(self.device)
            self.model.eval()
            self.status = "READY"
            return True
        except Exception as e:
            self.status = "BLOCKED"
            return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        if self.status != "READY":
            return self._default_output()

        try:
            if isinstance(image_input, str):
                img = Image.open(image_input).convert("RGB")
            elif isinstance(image_input, np.ndarray):
                img = Image.fromarray(image_input).convert("RGB")
            else:
                img = image_input

            tensor = self.transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

            pred_idx = int(np.argmax(probs))
            pred_class = CLASSES[pred_idx]
            conf = float(probs[pred_idx])

            # Confidence Calibration & Routing Policy
            if conf >= self.confidence_threshold:
                calibration_status = "HIGH_CONFIDENCE"
            elif conf >= 0.45:
                calibration_status = "LOW_CONFIDENCE"
            else:
                calibration_status = "AMBIGUOUS"

            return {
                "class": pred_class,
                "confidence": round(conf, 4),
                "calibration_status": calibration_status,
                "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}
            }
        except Exception:
            return self._default_output()

    def health_check(self) -> str:
        return self.status

    def _default_output(self) -> Dict[str, Any]:
        return {
            "class": "OTHER",
            "confidence": 0.0,
            "calibration_status": "AMBIGUOUS",
            "probabilities": {c: (1.0 if c == "OTHER" else 0.0) for c in CLASSES}
        }
