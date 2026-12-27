"""
Model Adapter Base Interface
Every model adapter must expose load(), predict(), normalize_output(), health_check()
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class BaseModelAdapter(ABC):
    def __init__(self, model_name: str, checkpoint_path: Optional[str] = None):
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.status = "BLOCKED"  # READY | BLOCKED | FAILED | NOT_APPLICABLE

    @abstractmethod
    def load(self) -> bool:
        pass

    @abstractmethod
    def predict(self, image_input: Any) -> Dict[str, Any]:
        pass

    def normalize_output(self, raw_prediction: Any, confidence: float = 0.0) -> Dict[str, Any]:
        text = str(raw_prediction).strip() if raw_prediction else ""
        return {
            "model": self.model_name,
            "status": self.status,
            "text": text,
            "confidence": confidence,
            "tokens": text.split(),
            "bbox": None,
            "metadata": {"checkpoint": self.checkpoint_path}
        }

    def health_check(self) -> str:
        return self.status
