import os

class CRNNAdapter:
    def __init__(self, checkpoint_path=r"E:\Trocr\phase34_ocr_product\04_models\crnn_ctc"):
        self.model_name = "crnn"
        self.status = "BLOCKED"
        self.reason = "CRNN weights/checkpoint file (.pth) absent in project codebase"
        self.checkpoint_path = checkpoint_path

    def load(self):
        # Explicit check for weights
        if os.path.exists(self.checkpoint_path):
            pth_files = [f for f in os.listdir(self.checkpoint_path) if f.endswith('.pth') or f.endswith('.pt')]
            if pth_files:
                self.status = "READY"
                self.reason = f"CRNN weights found: {pth_files[0]}"
            else:
                self.status = "BLOCKED"
                self.reason = "CRNN config directory exists but model weights (.pth) are absent"
        else:
            self.status = "BLOCKED"
            self.reason = "CRNN model checkpoint path does not exist"

    def predict(self, image_path):
        return {
            "status": self.status,
            "reason": self.reason,
            "candidates": []
        }
