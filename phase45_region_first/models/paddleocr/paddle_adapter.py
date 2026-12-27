"""
2. PaddleOCR Model Adapter
"""
from typing import Dict, Any
from phase45_region_first.models.base_adapter import BaseModelAdapter

class PaddleOCRAdapter(BaseModelAdapter):
    def __init__(self):
        super().__init__("PaddleOCR", "ppocr_v5")
        self.ocr_engine = None

    def load(self) -> bool:
        try:
            from paddleocr import PaddleOCR
            self.ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
            self.status = "READY"
            return True
        except Exception:
            self.status = "BLOCKED"
            return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        if self.status != "READY":
            return self.normalize_output("", 0.0)

        try:
            result = self.ocr_engine.ocr(image_input, cls=True)
            txts = []
            confs = []
            if result and result[0]:
                for line in result[0]:
                    txts.append(line[1][0])
                    confs.append(line[1][1])
            text = " ".join(txts)
            avg_conf = float(sum(confs)/len(confs)) if confs else 0.0
            return self.normalize_output(text, avg_conf)
        except Exception:
            return self.normalize_output("", 0.0)
