import os

class DonutAdapter:
    def __init__(self, checkpoint_path=r"E:\Trocr\phase34_ocr_product\04_models\donut"):
        self.model_name = "donut"
        self.status = "BLOCKED"
        self.reason = "Donut model weights/checkpoint (.bin/.safetensors) absent in project directory"
        self.checkpoint_path = checkpoint_path

    def load(self):
        if os.path.exists(self.checkpoint_path):
            weights = [f for f in os.listdir(self.checkpoint_path) if f.endswith(('.bin', '.safetensors', '.pt', '.pth'))]
            if weights:
                self.status = "READY"
                self.reason = f"Donut weights found: {weights[0]}"
            else:
                self.status = "BLOCKED"
                self.reason = "Donut config directory exists but model weight files are absent"
        else:
            self.status = "BLOCKED"
            self.reason = "Donut checkpoint directory does not exist"

    def predict(self, image_path):
        return {
            "status": self.status,
            "reason": self.reason,
            "candidates": []
        }
