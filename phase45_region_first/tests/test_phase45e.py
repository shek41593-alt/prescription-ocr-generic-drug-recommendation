"""
Unit & Integration Test Suite for Phase 45E Region OCR & Multi-Model Fusion
"""
import unittest
import os
from phase45_region_first.fusion.model_fusion import RegionOCRAdapterFusion, reconstruct_spatial_lines, normalize_ocr_text
from phase45_region_first.medicine.retriever import MedicineRetriever
from phase45_region_first.validation.safety_gate import SafetyGate

class TestPhase45E(unittest.TestCase):
    def test_text_normalization(self):
        text = "  Augmentin   625 mg \n "
        normalized = normalize_ocr_text(text)
        self.assertEqual(normalized, "Augmentin 625 mg")

    def test_fusion_engine_single_and_multi_model(self):
        fusion = RegionOCRAdapterFusion()
        
        # Single model test
        out_single = fusion.fuse_predictions([
            {"model_name": "TrOCR", "text": "Paracetamol 500mg", "confidence": 0.92, "status": "READY"}
        ])
        self.assertEqual(out_single["candidate"], "Paracetamol 500mg")
        self.assertEqual(out_single["agreement_status"], "SINGLE_MODEL")
        
        # Multi-model agreement test
        out_multi = fusion.fuse_predictions([
            {"model_name": "TrOCR", "text": "Dolo 650", "confidence": 0.90, "status": "READY"},
            {"model_name": "PaddleOCR", "text": "Dolo 650", "confidence": 0.95, "status": "READY"}
        ])
        self.assertEqual(out_multi["candidate"], "Dolo 650")
        self.assertEqual(out_multi["agreement_status"], "PERFECT_AGREEMENT")

    def test_spatial_line_reconstruction(self):
        regs = [
            {"region_id": "r1", "bbox": [10, 10, 100, 30], "candidate_text": "Tab"},
            {"region_id": "r2", "bbox": [110, 12, 200, 32], "candidate_text": "Augmentin"},
            {"region_id": "r3", "bbox": [10, 60, 100, 80], "candidate_text": "1-0-1"}
        ]
        lines = reconstruct_spatial_lines(regs, line_threshold_px=20)
        self.assertEqual(len(lines), 2)
        self.assertIn("Tab Augmentin", lines[0]["line_text"])

    def test_protected_model_integrity(self):
        self.assertTrue(os.path.exists("e:/Trocr/best"))

if __name__ == "__main__":
    unittest.main()
