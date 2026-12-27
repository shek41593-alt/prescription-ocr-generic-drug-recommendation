import os
import json
import uuid
import time
from models.trocr_adapter import TrOCRAdapter
from models.paddleocr_adapter import PaddleOCRAdapter
from models.crnn_adapter import CRNNAdapter
from models.donut_adapter import DonutAdapter
from models.glm_adapter import GLMAdapter

from preprocessing.image_preprocessor import normalize_image
from handwriting.handwriting_detector import detect_handwriting_regions
from fusion.model_fusion import ModelFusionEngine
from validation.medicine_retriever import MedicineRetriever
from validation.safety_gate import MedicineSafetyGate
from inference.cost_comparison import CostComparisonModule
from inference.pharmacy_routing import PharmacyRoutingModule

class UnifiedPrescriptionPipeline:
    def __init__(self):
        print("Initializing Unified Five-Model Prescription Pipeline...")
        # Initialize Adapters
        self.trocr = TrOCRAdapter()
        self.paddle = PaddleOCRAdapter()
        self.crnn = CRNNAdapter()
        self.donut = DonutAdapter()
        self.glm = GLMAdapter()

        # Load adapters
        self.trocr.load()
        self.paddle.load()
        self.crnn.load()
        self.donut.load()
        self.glm.load()

        # Sub-modules
        self.fusion_engine = ModelFusionEngine()
        self.retriever = MedicineRetriever()
        self.safety_gate = MedicineSafetyGate()
        self.cost_module = CostComparisonModule()
        self.routing_module = PharmacyRoutingModule()

    def process_prescription(self, image_path):
        req_id = str(uuid.uuid4())
        fn = os.path.basename(image_path)

        # 1. Preprocessing & Quality
        cv_img, meta_or_err = normalize_image(image_path)
        if cv_img is None:
            return {
                "request_id": req_id,
                "image": {"filename": fn, "quality_status": "FAILED", "handwriting_detected": None, "handwriting_regions": []},
                "ocr_candidates": [],
                "medicines": [],
                "validation": {"error": meta_or_err},
                "generic_options": [],
                "cost_comparison": {"status": "PRICE_DATA_UNAVAILABLE"},
                "pharmacy_routing": {"routing_status": "PHARMACY_DATA_UNAVAILABLE"},
                "human_review": {"required": True, "reason": "Image normalization failed"},
                "overall_status": "FAILED_IMAGE_VALIDATION"
            }

        # 2. Handwriting Region Detection
        hw_res = detect_handwriting_regions(cv_img)

        # 3. Five-Model Execution
        ocr_results = []
        
        # Executing available adapters
        trocr_res = self.trocr.predict(image_path)
        trocr_res["model"] = "trocr"
        ocr_results.append(trocr_res)

        paddle_res = self.paddle.predict(image_path)
        paddle_res["model"] = "paddleocr"
        ocr_results.append(paddle_res)

        crnn_res = self.crnn.predict(image_path)
        crnn_res["model"] = "crnn"
        ocr_results.append(crnn_res)

        donut_res = self.donut.predict(image_path)
        donut_res["model"] = "donut"
        ocr_results.append(donut_res)

        glm_res = self.glm.predict(image_path)
        glm_res["model"] = "glm"
        ocr_results.append(glm_res)

        # 4. Model Fusion
        fusion_out = self.fusion_engine.fuse(ocr_results)

        # 5. Medicine Retrieval & Safety Gate
        primary_text = fusion_out.get("primary_candidate")
        retrieval_out = self.retriever.match(primary_text)
        safety_out = self.safety_gate.evaluate(retrieval_out)

        # 6. Cost Comparison & Pharmacy Routing
        cost_out = self.cost_module.evaluate(retrieval_out)
        routing_out = self.routing_module.route(retrieval_out)

        overall_status = "SUCCESS" if safety_out["passed"] else "HUMAN_REVIEW_REQUIRED"

        return {
            "request_id": req_id,
            "image": {
                "filename": fn,
                "quality_status": meta_or_err.get("quality_status", "UNKNOWN"),
                "handwriting_detected": hw_res.get("handwriting_detected"),
                "handwriting_regions": hw_res.get("handwriting_regions", [])
            },
            "ocr_candidates": fusion_out.get("fused_candidates", []),
            "medicines": [retrieval_out] if primary_text else [],
            "validation": safety_out,
            "generic_options": [],
            "cost_comparison": cost_out,
            "pharmacy_routing": routing_out,
            "human_review": {
                "required": not safety_out["passed"],
                "reason": safety_out.get("reason")
            },
            "overall_status": overall_status
        }
