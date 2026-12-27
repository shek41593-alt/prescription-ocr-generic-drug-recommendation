"""
3. CRNN Model Adapter (Sequence OCR Baseline)
"""
from typing import Dict, Any
from phase45_region_first.models.base_adapter import BaseModelAdapter

class CRNNAdapter(BaseModelAdapter):
    def __init__(self, checkpoint_path: str = "checkpoints/crnn_best.pth"):
        super().__init__("CRNN", checkpoint_path)

    def load(self) -> bool:
        # Currently no pre-trained standalone CRNN weight file exists in project repository
        self.status = "BLOCKED"
        return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        return self.normalize_output("", 0.0)
