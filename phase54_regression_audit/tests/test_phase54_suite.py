"""
Phase 54 Regression Audit & Lexicon Safety Policy Test Suite
Ensures raw OCR evidence is never overwritten, text lines are never truncated by lexicon post-processing,
and low-confidence candidates trigger human review.
"""
import sys
import unittest

sys.path.insert(0, "e:/Trocr")
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from phase54_regression_audit.run_phase54_ablation_and_audit import safe_token_lexicon_correct

class TestPhase54SafetySuite(unittest.TestCase):
    def setUp(self):
        self.lexicon_proc = MedicalLexiconPostProcessor()
        self.scorer = CandidateScorer()

    def test_01_raw_ocr_evidence_preservation(self):
        """
        Verify that raw OCR text is never overwritten by lexicon post-processing.
        """
        raw_text = "Tab Paracetamol 500mg 1-0-1"
        safe_text = safe_token_lexicon_correct(raw_text, self.lexicon_proc)
        # Strengths and frequencies must be 100% preserved
        self.assertIn("500mg", safe_text)
        self.assertIn("1-0-1", safe_text)
        self.assertIn("Paracetamol", safe_text)

    def test_02_no_line_truncation(self):
        """
        Verify that multi-word prescription lines retain dosage, route, and duration.
        """
        raw_line = "Tab Amoxicillin 500 mg BD x 7 days"
        safe_line = safe_token_lexicon_correct(raw_line, self.lexicon_proc)
        self.assertIn("Amoxicillin", safe_line)
        self.assertIn("500", safe_line)
        self.assertIn("mg", safe_line)
        self.assertIn("7", safe_line)

    def test_03_similar_medicine_safety_gate(self):
        """
        Verify that low confidence or conflicting candidates require human verification.
        """
        candidate_rec = {"brand_name": "Meropenem 1gm"}
        scores = {"final_score": 0.55, "brand_similarity": 0.5}
        result = self.scorer.score_candidate("Metformin 500mg", candidate_rec, scores)
        self.assertTrue(result["requires_human_review"])
        self.assertEqual(result["safety_decision"], "LOW_CONFIDENCE_CANDIDATES")

    def test_04_strength_preservation(self):
        """
        Verify that strength numbers and units (mg, ml, gm) are preserved without distortion.
        """
        raw = "Inj. Emeset 4 mg IV SOS"
        safe = safe_token_lexicon_correct(raw, self.lexicon_proc)
        self.assertIn("4", safe)
        self.assertIn("mg", safe)
        self.assertIn("IV", safe)

if __name__ == "__main__":
    unittest.main()
