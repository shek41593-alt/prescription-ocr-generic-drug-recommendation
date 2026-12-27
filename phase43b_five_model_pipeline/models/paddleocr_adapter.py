import os

class PaddleOCRAdapter:
    def __init__(self):
        self.model_name = "paddleocr"
        self.status = "PARTIAL"
        self.reason = "PaddleOCR package available, engine execution lightweight configured"
        self.engine = None

    def load(self):
        try:
            from paddleocr import PaddleOCR
            # Lightweight init
            self.engine = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)
            self.status = "READY"
            self.reason = "PaddleOCR engine initialized successfully"
        except Exception as e:
            self.status = "BLOCKED"
            self.reason = f"PaddleOCR import/init error: {str(e)}"

    def predict(self, image_path):
        if self.status != "READY":
            return {
                "status": self.status,
                "reason": self.reason,
                "candidates": []
            }
        try:
            res = self.engine.ocr(image_path, cls=False)
            candidates = []
            if res and res[0]:
                for line in res[0]:
                    bbox = line[0] # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                    text, conf = line[1]
                    # Flatten bbox to [x1, y1, x2, y2]
                    x1 = min(pt[0] for pt in bbox)
                    y1 = min(pt[1] for pt in bbox)
                    x2 = max(pt[0] for pt in bbox)
                    y2 = max(pt[1] for pt in bbox)
                    candidates.append({
                        "text": text,
                        "normalized_text": text.strip().lower(),
                        "confidence": float(conf),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "source_model": "paddleocr",
                        "field_type": "text_region",
                        "provenance": "EXPLICIT",
                        "status": "CANDIDATE"
                    })
            return {
                "status": "SUCCESS",
                "candidates": candidates
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "reason": str(e),
                "candidates": []
            }
