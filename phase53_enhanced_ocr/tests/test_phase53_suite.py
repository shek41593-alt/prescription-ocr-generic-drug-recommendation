"""
Phase 53 Enhanced OCR & Medical Lexicon System Unit Test Suite
"""
import unittest
import numpy as np
import os
import sys

sys.path.insert(0, "e:/Trocr")
from phase53_enhanced_ocr.preprocessing.crop_preprocessor import CropPreprocessor
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor
from phase53_enhanced_ocr.models.enhanced_trocr import EnhancedTrOCRAdapter
from phase53_enhanced_ocr.fusion.lexicon_fusion import LexiconAwareOCRAdapterFusion

class TestPhase53Suite(unittest.TestCase):
    def setUp(self):
        self.preprocessor = CropPreprocessor()
        self.lexicon_processor = MedicalLexiconPostProcessor()
        self.fusion = LexiconAwareOCRAdapterFusion()

    def test_01_crop_preprocessor(self):
        dummy_crop = np.ones((40, 150, 3), dtype=np.uint8) * 200
        enhanced = self.preprocessor.enhance_crop(dummy_crop, target_height=96)
        self.assertIsNotNone(enhanced)
        self.assertEqual(enhanced.shape[0], 96)
        self.assertGreater(enhanced.shape[1], 150)

    def test_02_lexicon_spell_correction(self):
        test_cases = [
            ("Neo mycin-5", "Neomycin"),
            ("tab atcomine", "Tab Atcomine"),
            ("tab uriguard", "Tab Uriguard"),
            ("Paracetamol 650mg", "Paracetamol 650mg")
        ]
        for raw_in, expected_out in test_cases:
            res = self.lexicon_processor.correct_ocr_text(raw_in)
            self.assertEqual(res["corrected_text"], expected_out)

    def test_03_lexicon_fusion(self):
        model_outputs = [
            {"model_name": "PaddleOCR", "text": "tab atcomine", "confidence": 0.82, "status": "READY"},
            {"model_name": "EnhancedTrOCR", "text": "Atcomine 500mg", "confidence": 0.90, "status": "READY"}
        ]
        fused = self.fusion.fuse_predictions(model_outputs)
        self.assertEqual(fused["status"], "ACCEPT")
        self.assertIn("Atcomine", fused["candidate"])

    def test_04_enhanced_trocr_adapter_load(self):
        adapter = EnhancedTrOCRAdapter(checkpoint_path="e:/Trocr/best")
        loaded = adapter.load()
        self.assertTrue(loaded)
        self.assertEqual(adapter.status, "READY")

if __name__ == "__main__":
    unittest.main()
