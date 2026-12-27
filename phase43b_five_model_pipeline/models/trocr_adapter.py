import os
import json
import time

class BaseAdapter:
    def __init__(self, model_name):
        self.model_name = model_name
        self.status = "BLOCKED"
        self.reason = "Not initialized"

    def load(self):
        raise NotImplementedError

    def predict(self, image_path):
        raise NotImplementedError

    def normalize_output(self, raw_output):
        raise NotImplementedError

class TrOCRAdapter(BaseAdapter):
    def __init__(self, checkpoint_path=r"E:\Trocr\best"):
        super().__init__("trocr")
        self.checkpoint_path = checkpoint_path
        self.processor = None
        self.model = None

    def load(self):
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            if os.path.exists(self.checkpoint_path):
                self.processor = TrOCRProcessor.from_pretrained(self.checkpoint_path)
                self.model = VisionEncoderDecoderModel.from_pretrained(self.checkpoint_path)
                self.model.eval()
                self.status = "READY"
                self.reason = "Checkpoint loaded successfully from E:\\Trocr\\best"
            else:
                self.status = "BLOCKED"
                self.reason = f"Checkpoint path missing: {self.checkpoint_path}"
        except Exception as e:
            self.status = "BLOCKED"
            self.reason = f"Dependency/Loading Error: {str(e)}"

    def predict(self, image_path):
        if self.status != "READY":
            return {
                "status": self.status,
                "reason": self.reason,
                "candidates": []
            }
        try:
            import torch
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            pixel_values = self.processor(img, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values)
            pred_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return {
                "status": "SUCCESS",
                "candidates": [
                    {
                        "text": pred_text,
                        "normalized_text": pred_text.strip().lower(),
                        "confidence": None, # TrOCR greedy generation does not emit explicit confidence without logit scoring
                        "bbox": None,
                        "source_model": "trocr",
                        "field_type": "medicine_text",
                        "provenance": "EXPLICIT",
                        "status": "CANDIDATE"
                    }
                ]
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "reason": str(e),
                "candidates": []
            }
