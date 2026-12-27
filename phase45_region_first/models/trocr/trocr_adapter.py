"""
1. TrOCR Model Adapter (Optimized Input Resizing & Fast CPU Generation)
"""
import os
import cv2
import numpy as np
from typing import Dict, Any
from PIL import Image
from phase45_region_first.models.base_adapter import BaseModelAdapter

class TrOCRAdapter(BaseModelAdapter):
    def __init__(self, checkpoint_path: str = "e:/Trocr/best"):
        super().__init__("TrOCR", checkpoint_path)
        self.processor = None
        self.model = None

    def load(self) -> bool:
        if not os.path.exists(self.checkpoint_path):
            self.status = "BLOCKED"
            return False
            
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self.processor = TrOCRProcessor.from_pretrained(self.checkpoint_path)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.checkpoint_path)
            self.model.eval()
            self.status = "READY"
            return True
        except Exception as e:
            self.status = "BLOCKED"
            return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        if self.status != "READY":
            return self.normalize_output("", 0.0)

        try:
            import torch

            if isinstance(image_input, str):
                image = Image.open(image_input).convert("RGB")
            elif isinstance(image_input, np.ndarray):
                img_np = image_input.copy()
                h, w = img_np.shape[:2]
                if h > 64:
                    new_w = max(16, int(w * (64.0 / h)))
                    img_np = cv2.resize(img_np, (new_w, 64), interpolation=cv2.INTER_AREA)
                if len(img_np.shape) == 2:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
                elif img_np.shape[2] == 3:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(img_np)
            else:
                image = image_input

            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values, max_new_tokens=32)
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return self.normalize_output(generated_text, confidence=0.88)
        except Exception as e:
            return self.normalize_output("", 0.0)
