"""
Unit & Integration Test Suite for Phase 46B Generic Recommendation Engine
"""
import unittest
import os
import hashlib
from phase45_region_first.phase46b.recommendation.recommendation_engine import RecommendationEngine, SafetyGate46B

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase46B(unittest.TestCase):
    def setUp(self):
        self.engine = RecommendationEngine()
        self.gate = SafetyGate46B()

    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_name_only_cannot_auto_confirm(self):
        # PAN 40 should retrieve PAN -> Pantoprazole but flag HUMAN_VERIFICATION_REQUIRED because KB strength is UNKNOWN
        res = self.engine.evaluate_ocr_text("PAN 40")
        self.assertEqual(res["generic_name"], "Pantoprazole")
        self.assertEqual(res["decision"], "HUMAN_VERIFICATION_REQUIRED")

    def test_strength_mismatch_rejection(self):
        candidate = {
            "brand_name": "Dolo",
            "generic_name": "Paracetamol",
            "name_similarity": 0.95,
            "composition_match": "COMPOSITION_MATCH",
            "strength_match": "STRENGTH_MISMATCH",
            "dosage_form_match": "FORM_UNKNOWN",
            "has_explicit_kb_mapping": True
        }
        res = self.gate.validate_candidate(candidate)
        self.assertEqual(res["decision"], "REJECTED")

    def test_composition_mismatch_rejection(self):
        candidate = {
            "brand_name": "Augmentin",
            "generic_name": "Amoxicillin",
            "name_similarity": 0.90,
            "composition_match": "COMPOSITION_MISMATCH",
            "strength_match": "STRENGTH_MATCH",
            "dosage_form_match": "FORM_UNKNOWN",
            "has_explicit_kb_mapping": True
        }
        res = self.gate.validate_candidate(candidate)
        self.assertEqual(res["decision"], "REJECTED")

    def test_price_data_unavailable(self):
        res = self.engine.evaluate_ocr_text("Crocin 500")
        self.assertEqual(res["price"], "PRICE_DATA_UNAVAILABLE")

if __name__ == "__main__":
    unittest.main()
