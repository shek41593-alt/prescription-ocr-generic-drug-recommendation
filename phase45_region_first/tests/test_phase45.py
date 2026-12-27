"""
Phase 45 Unit Test Suite (Python Standard Unittest)
"""
import unittest
import os
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation
from phase45_region_first.models.trocr.trocr_adapter import TrOCRAdapter
from phase45_region_first.models.paddleocr.paddle_adapter import PaddleOCRAdapter
from phase45_region_first.fusion.model_fusion import RegionOCRAdapterFusion
from phase45_region_first.medicine.retriever import MedicineRetriever
from phase45_region_first.validation.safety_gate import SafetyGate

class TestPhase45(unittest.TestCase):
    def test_region_schema(self):
        reg = RegionAnnotation(
            region_id="r1",
            bbox=[10, 10, 100, 50],
            region_type="HANDWRITTEN",
            text_type="LINE"
        )
        doc = DocumentRegionSchema(
            image_id="img1",
            image_path="test.jpg",
            width=500,
            height=500,
            regions=[reg]
        )
        self.assertEqual(len(doc.regions), 1)
        self.assertEqual(doc.regions[0].region_type, "HANDWRITTEN")

    def test_model_adapters_load(self):
        trocr = TrOCRAdapter()
        paddle = PaddleOCRAdapter()
        self.assertEqual(trocr.model_name, "TrOCR")
        self.assertEqual(paddle.model_name, "PaddleOCR")

    def test_fusion_engine(self):
        fusion = RegionOCRAdapterFusion()
        preds = [
            {"model": "TrOCR", "status": "READY", "text": "Augmentin 625", "confidence": 0.88},
            {"model": "PaddleOCR", "status": "READY", "text": "Augmentin 625", "confidence": 0.90}
        ]
        res = fusion.fuse_predictions(preds)
        self.assertEqual(res["candidate"], "Augmentin 625")
        self.assertEqual(res["agreement_status"], "PERFECT_AGREEMENT")

    def test_medicine_retriever(self):
        retriever = MedicineRetriever()
        res = retriever.retrieve("Augmenin 625")
        self.assertEqual(res["candidate_medicine"], "Augmentin 625mg")
        self.assertGreater(res["similarity"], 0.7)

    def test_safety_gate(self):
        gate = SafetyGate()
        ocr = {"confidence": 0.9}
        med = {"candidate_medicine": "Augmentin 625mg", "similarity": 0.9}
        res = gate.validate(ocr, med)
        self.assertTrue(res["is_safe"])
        self.assertEqual(res["status"], "SAFE")

    def test_protected_assets_integrity(self):
        self.assertTrue(os.path.exists("e:/Trocr/best"))

if __name__ == "__main__":
    unittest.main()
