import os
import sys
import json
import unittest

sys.path.insert(0, r"E:\Trocr\phase43b_five_model_pipeline")

from models.trocr_adapter import TrOCRAdapter
from models.paddleocr_adapter import PaddleOCRAdapter
from models.crnn_adapter import CRNNAdapter
from models.donut_adapter import DonutAdapter
from models.glm_adapter import GLMAdapter

from preprocessing.image_preprocessor import validate_image, normalize_image
from handwriting.handwriting_detector import detect_handwriting_regions
from fusion.model_fusion import ModelFusionEngine
from validation.medicine_retriever import MedicineRetriever
from validation.safety_gate import MedicineSafetyGate
from inference.cost_comparison import CostComparisonModule
from inference.pharmacy_routing import PharmacyRoutingModule
from inference.pipeline import UnifiedPrescriptionPipeline

DEV_IMAGE_PATH = r"E:\Trocr\test_images\prescription_01.jpg"

class TestPhase43BPipeline(unittest.TestCase):

    def test_01_image_validation(self):
        is_valid, msg, meta = validate_image(DEV_IMAGE_PATH)
        self.assertTrue(is_valid)
        self.assertEqual(msg, "VALID")
        self.assertIsNotNone(meta)

    def test_02_invalid_image(self):
        is_valid, msg, meta = validate_image(r"E:\Trocr\test_images\non_existent.jpg")
        self.assertFalse(is_valid)

    def test_03_preprocessing(self):
        cv_img, meta = normalize_image(DEV_IMAGE_PATH)
        self.assertIsNotNone(cv_img)
        self.assertIn("quality_status", meta)

    def test_04_handwriting_detection_schema(self):
        cv_img, _ = normalize_image(DEV_IMAGE_PATH)
        res = detect_handwriting_regions(cv_img)
        self.assertIn("handwriting_detected", res)
        self.assertIn("handwriting_regions", res)

    def test_05_trocr_adapter(self):
        adapter = TrOCRAdapter()
        adapter.load()
        self.assertIn(adapter.status, ["READY", "BLOCKED"])

    def test_06_paddleocr_adapter(self):
        adapter = PaddleOCRAdapter()
        adapter.load()
        self.assertIn(adapter.status, ["READY", "BLOCKED", "PARTIAL"])

    def test_07_crnn_adapter_blocked(self):
        adapter = CRNNAdapter()
        adapter.load()
        self.assertEqual(adapter.status, "BLOCKED")

    def test_08_donut_adapter_blocked(self):
        adapter = DonutAdapter()
        adapter.load()
        self.assertEqual(adapter.status, "BLOCKED")

    def test_09_glm_adapter_blocked(self):
        adapter = GLMAdapter()
        adapter.load()
        self.assertEqual(adapter.status, "BLOCKED")

    def test_10_fusion_layer(self):
        fusion = ModelFusionEngine()
        mock_res = [
            {"model": "trocr", "status": "READY", "candidates": [{"text": "Augmentin", "normalized_text": "augmentin", "confidence": None, "source_model": "trocr"}]},
            {"model": "paddleocr", "status": "READY", "candidates": [{"text": "Augmentin", "normalized_text": "augmentin", "confidence": 0.92, "source_model": "paddleocr"}]}
        ]
        out = fusion.fuse(mock_res)
        self.assertEqual(out["primary_candidate"], "Augmentin")

    def test_11_medicine_retrieval(self):
        retriever = MedicineRetriever()
        out = retriever.match("Augmentin")
        self.assertIn("validation_status", out)

    def test_12_safety_gate(self):
        gate = MedicineSafetyGate()
        res = gate.evaluate({"validation_status": "MATCHED_WITH_CONFIDENCE", "confidence": 0.95})
        self.assertTrue(res["passed"])
        self.assertEqual(res["status"], "CONFIRMED")

    def test_13_unknown_medicine_safety_gate(self):
        gate = MedicineSafetyGate()
        res = gate.evaluate({"validation_status": "UNKNOWN", "confidence": None})
        self.assertFalse(res["passed"])
        self.assertEqual(res["status"], "UNKNOWN")

    def test_14_cost_comparison_unavailable(self):
        cost = CostComparisonModule()
        out = cost.evaluate({"validation_status": "UNKNOWN"})
        self.assertEqual(out["status"], "PRICE_DATA_UNAVAILABLE")

    def test_15_pharmacy_routing_unavailable(self):
        routing = PharmacyRoutingModule()
        out = routing.route({"validation_status": "UNKNOWN"})
        self.assertEqual(out["routing_status"], "PHARMACY_DATA_UNAVAILABLE")

    def test_16_end_to_end_smoke_test(self):
        pipeline = UnifiedPrescriptionPipeline()
        res = pipeline.process_prescription(DEV_IMAGE_PATH)
        self.assertIn("request_id", res)
        self.assertIn("overall_status", res)
        print("\n--- End-to-End Smoke Test Execution JSON ---")
        print(json.dumps(res, indent=2))

if __name__ == "__main__":
    unittest.main()
