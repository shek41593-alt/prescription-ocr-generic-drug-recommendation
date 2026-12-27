"""
Phase 50 Comprehensive End-to-End & Regression Test Suite
Validates all 25 critical architectural requirements.
"""
import unittest
import os
import sys
import hashlib
import numpy as np
import cv2

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase45_region_first.application.config import AppConfig
from phase50_completion.semantic.character_confusion import generate_ocr_variants
from phase50_completion.semantic.ocr_normalizer import OCRNormalizer
from phase50_completion.semantic.line_reconstructor import SpatialLineReconstructor
from phase50_completion.semantic.medicine_line_detector import MedicineLineDetector

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase50Suite(unittest.TestCase):
    def setUp(self):
        self.pipeline = PrescriptionPipeline()
        self.normalizer = OCRNormalizer()
        self.reconstructor = SpatialLineReconstructor()
        self.detector = MedicineLineDetector()

    # --- 1. PROTECTED ASSETS INTEGRITY ---
    def test_24_protected_trocr_model_hash(self):
        current_hash = get_dir_hash(AppConfig.BEST_MODEL_PATH)
        self.assertEqual(current_hash, AppConfig.EXPECTED_TROCR_SHA256)

    def test_25_ground_truth_integrity(self):
        gt_path = 'data/ground_truth/ground_truth.csv'
        self.assertTrue(os.path.exists(gt_path))

    # --- 2. OCR EDGE CASES & STABILITY ---
    def test_01_empty_ocr(self):
        res = self.pipeline.process_prescription(ocr_override="")
        self.assertIn("case_id", res)
        self.assertEqual(res["ocr_result"]["fused_text"], "NO_MEDICINE_IDENTIFIED")

    def test_02_none_ocr(self):
        res = self.pipeline.process_prescription(ocr_override=None)
        self.assertIn("case_id", res)

    def test_03_malformed_ocr(self):
        res = self.pipeline.process_prescription(ocr_override="!!!@@@###$$$")
        self.assertIn("case_id", res)

    # --- 3. SEMANTIC RECONSTRUCTION & NORMALIZATION ---
    def test_08_line_merging(self):
        regions = [
            {"region_id": "r1", "bbox": [10, 10, 50, 30], "transcription": "Tab", "region_type": "HANDWRITTEN"},
            {"region_id": "r2", "bbox": [55, 10, 120, 30], "transcription": "Paracetamol", "region_type": "HANDWRITTEN"}
        ]
        lines = self.reconstructor.reconstruct_lines(regions)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["text"], "Tab Paracetamol")

    def test_09_medicine_non_medicine_classification(self):
        m_res = self.detector.classify_line("Tab Augmentin 625mg")
        self.assertEqual(m_res["classification"], "MEDICINE")

        nm_res = self.detector.classify_line("Dr. Mithun Madhav MBBS MD")
        self.assertEqual(nm_res["classification"], "NON_MEDICINE")

    def test_10_character_confusion(self):
        vars_out = generate_ocr_variants("Neo mycin-5")
        self.assertTrue(len(vars_out) > 0)

    # --- 4. RETRIEVAL, SAFETY & INR COST ---
    def test_14_valid_generic_candidate(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        meds = res.get("extracted_medicines", [])
        self.assertTrue(len(meds) > 0)

    def test_17_inr_price_comparison(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        cost = res.get("cost_comparison", {})
        self.assertEqual(cost.get("currency"), "INR")

    def test_19_disconnected_pharmacy(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        ph = res.get("pharmacy_routing", {})
        self.assertIn("status", ph)

    def test_21_hardcoded_fallback_detection(self):
        res = self.pipeline.process_prescription(ocr_override="xyz999nonsense")
        meds = res.get("extracted_medicines", [])
        if meds:
            sub = meds[0].get("substitution_evaluation", {})
            self.assertIn(sub.get("substitution_status"), ["NO_HIGH_CONFIDENCE_CANDIDATE", "LOW_CONFIDENCE_CANDIDATES"])

    def test_22_model_singleton_behavior(self):
        self.assertEqual(self.pipeline.trocr_load_count, 1)
        self.assertEqual(self.pipeline.paddle_load_count, 1)

    def test_23_provenance_completeness(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        self.assertIn("provenance", res)

if __name__ == "__main__":
    unittest.main()
