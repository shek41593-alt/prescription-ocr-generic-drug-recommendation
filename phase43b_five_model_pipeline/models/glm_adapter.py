import os

class GLMAdapter:
    def __init__(self, checkpoint_path=r"E:\Trocr\phase34_ocr_product\04_models\glm_ocr"):
        self.model_name = "glm"
        self.status = "BLOCKED"
        self.reason = "GLM Vision model weights absent in local workspace"
        self.checkpoint_path = checkpoint_path

    def load(self):
        if os.path.exists(self.checkpoint_path):
            weights = [f for f in os.listdir(self.checkpoint_path) if f.endswith(('.bin', '.safetensors', '.pt', '.pth'))]
            if weights:
                self.status = "READY"
                self.reason = f"GLM weights found: {weights[0]}"
            else:
                self.status = "BLOCKED"
                self.reason = "GLM config directory exists but weight files are absent"
        else:
            self.status = "BLOCKED"
            self.reason = "GLM checkpoint directory does not exist"

    def predict(self, image_path):
        return {
            "status": self.status,
            "reason": self.reason,
            "candidates": []
        }
