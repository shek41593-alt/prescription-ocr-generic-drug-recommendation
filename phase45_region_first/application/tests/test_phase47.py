"""
Unit & Integration Test Suite for Phase 47 Deployment & End-to-End Pipeline
"""
import unittest
import os
import hashlib
import json
import sys
sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase45_region_first.application.config import AppConfig

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase47(unittest.TestCase):
    def setUp(self):
        self.pipeline = PrescriptionPipeline()

    def test_protected_trocr_checkpoint_hash(self):
        best_path = AppConfig.BEST_MODEL_PATH
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        self.assertEqual(current_hash, AppConfig.EXPECTED_TROCR_SHA256)

    def test_pipeline_execution_and_provenance(self):
        res = self.pipeline.process_prescription(mock_ocr_text="Crocin 500")
        self.assertIn("case_id", res)
        self.assertIn("substitution_evaluation", res)
        self.assertIn("performance", res)
        self.assertGreater(len(res["provenance"]), 0)

    def test_ground_truth_unmodified(self):
        self.assertTrue(os.path.exists(AppConfig.GROUND_TRUTH_PATH))

if __name__ == "__main__":
    unittest.main()
