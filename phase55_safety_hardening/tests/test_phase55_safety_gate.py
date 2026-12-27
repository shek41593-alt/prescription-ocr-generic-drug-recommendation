"""
Phase 55 Safety Gate Hardening & Regression Audit Test Suite
Verifies instruction grounding, multi-medicine line handling, automated approval blocking,
environment security, and local OCR fallback.
"""
import sys
import os
import unittest

sys.path.insert(0, "e:/Trocr")

from backend.app.services.gemini_prescription_analyzer import GeminiPrescriptionAnalyzer, GeminiLineAnalysis
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from phase51_recognition_optimization.semantic.medicine_line_splitter import MedicineLineSplitter
from phase50_completion.semantic.context_reconstructor import PrescriptionContextReconstructor

class TestPhase55SafetyGateSuite(unittest.TestCase):
    def setUp(self):
        self.scorer = CandidateScorer()
        self.splitter = MedicineLineSplitter()
        self.reconstructor = PrescriptionContextReconstructor()

    def test_01_unsupported_instruction_blocks_automated_approval(self):
        """
        Verify that Gemini inventing '1-0-1 after food' from 'Tab Augmentin 625mg'
        triggers UNSUPPORTED_INSTRUCTION_GENERATED and forces human verification.
        """
        cand_rec = {"brand_name": "Augmentin 625mg Tablet", "generic_name": "Amoxicillin-Clavulanate"}
        comp_scores = {"brand_similarity": 0.95, "final_score": 0.92, "strength_similarity": 1.0, "dosage_form_similarity": 1.0}

        score_res = self.scorer.score_candidate(
            query_text="Tab Augmentin 625mg",
            candidate_rec=cand_rec,
            component_scores=comp_scores,
            has_unsupported_instructions=True
        )

        self.assertEqual(score_res["safety_decision"], "UNSUPPORTED_INSTRUCTION_GENERATED")
        self.assertTrue(score_res["requires_human_review"])
        self.assertIn("not supported by source OCR text", score_res["reason"])

    def test_02_multi_medicine_line_splitting_and_review(self):
        """
        Verify that 'tab atcomine tab uriguard' is split into 2 independent fragments
        and triggers MULTI_MEDICINE_LINE_AMBIGUITY for pharmacist review.
        """
        split_res = self.splitter.split_line("tab atcomine tab uriguard")
        fragments = split_res["medicine_fragments"]
        
        self.assertEqual(len(fragments), 2)
        self.assertEqual(fragments[0], "tab atcomine")
        self.assertEqual(fragments[1], "tab uriguard")

        score_res = self.scorer.score_candidate(
            query_text="tab atcomine",
            candidate_rec={"brand_name": "Atcomin Tablet"},
            component_scores={"final_score": 0.88},
            is_multi_medicine_line=True
        )

        self.assertEqual(score_res["safety_decision"], "MULTI_MEDICINE_LINE_AMBIGUITY")
        self.assertTrue(score_res["requires_human_review"])

    def test_03_engine_disagreement_forces_human_review(self):
        """
        Verify that conflicting OCR engine outputs trigger OCR_ENGINE_DISAGREEMENT.
        """
        score_res = self.scorer.score_candidate(
            query_text="tab paracetamol",
            candidate_rec={"brand_name": "Paracetamol Tablet"},
            component_scores={"final_score": 0.90},
            ocr_conflict=True
        )
        self.assertEqual(score_res["safety_decision"], "OCR_ENGINE_DISAGREEMENT")
        self.assertTrue(score_res["requires_human_review"])

    def test_04_moderate_confidence_requires_human_review(self):
        """
        Verify that confidence scores between 0.65 and 0.85 require human review.
        """
        score_res = self.scorer.score_candidate(
            query_text="tab neomycin 500",
            candidate_rec={"brand_name": "Neomycin 500mg Tablet"},
            component_scores={"final_score": 0.78}
        )
        self.assertEqual(score_res["safety_decision"], "HUMAN_VERIFICATION_REQUIRED")
        self.assertTrue(score_res["requires_human_review"])

    def test_05_high_confidence_clean_candidate_eligible(self):
        """
        Verify that only clean, high-confidence (>0.85) candidates without conflicts get approval.
        """
        score_res = self.scorer.score_candidate(
            query_text="Tab Augmentin 625mg",
            candidate_rec={"brand_name": "Augmentin 625mg Tablet"},
            component_scores={"final_score": 0.94, "strength_similarity": 1.0, "dosage_form_similarity": 1.0},
            has_unsupported_instructions=False,
            is_multi_medicine_line=False,
            ocr_conflict=False
        )
        self.assertEqual(score_res["safety_decision"], "CANDIDATE_ELIGIBLE_FOR_RECOMMENDATION")
        self.assertFalse(score_res["requires_human_review"])

    def test_06_metadata_and_advice_never_become_medications(self):
        """
        Verify that patient metadata and non-medication advice are categorized properly
        and never passed to medicine retrieval as medication candidates.
        """
        lines = [
            {"line_id": "1", "text": "Patient Name: Rajesh Sharma Age: 50"},
            {"line_id": "2", "text": "Drink warm water and rest for 5 days"}
        ]
        ctx = self.reconstructor.process_context(lines)
        self.assertIn("Rajesh Sharma", ctx["patient"].get("raw", ""))
        self.assertEqual(len(ctx["non_med_advice"]), 1)
        self.assertEqual(len(ctx["candidate_medicine_lines"]), 0)

    def test_07_gemini_fallback_mode_on_missing_or_failed_key(self):
        """
        Verify that empty API key gracefully triggers fallback mode without breaking local OCR.
        """
        analyzer = GeminiPrescriptionAnalyzer(api_key="")
        self.assertFalse(analyzer.is_available())
        res = analyzer.analyze_prescription_lines([{"line_id": "1", "text": "Tab Augmentin 625mg"}])
        self.assertEqual(res["status"], "GEMINI_SERVICE_UNAVAILABLE")
        self.assertEqual(res["analyses"], [])

if __name__ == "__main__":
    unittest.main()
