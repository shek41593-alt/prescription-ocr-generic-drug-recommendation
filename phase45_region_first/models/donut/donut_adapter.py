"""
4. Donut Model Adapter (Document Understanding Transformer)
"""
from typing import Dict, Any
from phase45_region_first.models.base_adapter import BaseModelAdapter

class DonutAdapter(BaseModelAdapter):
    def __init__(self, checkpoint_path: str = "naver-clova-ix/donut-base"):
        super().__init__("Donut", checkpoint_path)

    def load(self) -> bool:
        # Currently no structured medical prescription fine-tuned Donut weights available
        self.status = "BLOCKED"
        return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        return self.normalize_output("", 0.0)
