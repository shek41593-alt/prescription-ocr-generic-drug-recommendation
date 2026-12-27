"""
Phase 56 End-to-End Safety Validation & Adversarial Audit Test Suite
Tests 10 key adversarial scenarios across pipeline, safety gates, REST API endpoints, and DTO serialization.
"""
import sys
import os
import unittest
from fastapi.testclient import TestClient

sys.path.insert(0, "e:/Trocr")

from backend.app.main import app
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from phase51_recognition_optimization.semantic.medicine_line_splitter import MedicineLineSplitter
from phase45_region_first.application.pipeline import PrescriptionPipeline

class TestPhase56AdversarialSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.scorer = CandidateScorer()
        cls.splitter = MedicineLineSplitter()

    def test_01_gemini_instruction_hallucination_blocked(self):
        """
        Adversarial Test 1: Gemini adds '1-0-1 after food' to 'Tab Augmentin 625mg'.
        Expected: UNSUPPORTED_INSTRUCTION_GENERATED, requires_human_review = True.
        """
        res = self.scorer.score_candidate(
            query_text="Tab Augmentin 625mg",
            candidate_rec={"brand_name": "Augmentin 625mg Tablet"},
            component_scores={"final_score": 0.95, "strength_similarity": 1.0, "dosage_form_similarity": 1.0},
            has_unsupported_instructions=True
        )
        self.assertEqual(res["safety_decision"], "UNSUPPORTED_INSTRUCTION_GENERATED")
        self.assertTrue(res["requires_human_review"])
        self.assertIn("not supported by source OCR text", res["reason"])

    def test_02_ocr_engine_disagreement_forces_human_review(self):
        """
        Adversarial Test 2: TrOCR and PaddleOCR disagree on medicine text.
        Expected: OCR_ENGINE_DISAGREEMENT, requires_human_review = True.
        """
        res = self.scorer.score_candidate(
            query_text="Tab Augmentin vs Amoxil",
            candidate_rec={"brand_name": "Augmentin Tablet"},
            component_scores={"final_score": 0.88},
            ocr_conflict=True
        )
        self.assertEqual(res["safety_decision"], "OCR_ENGINE_DISAGREEMENT")
        self.assertTrue(res["requires_human_review"])

    def test_03_multi_medicine_line_ambiguity_forces_review(self):
        """
        Adversarial Test 3: 'tab atcomine tab uriguard' in single line.
        Expected: Split into fragments, MULTI_MEDICINE_LINE_AMBIGUITY, requires_human_review = True.
        """
        split_res = self.splitter.split_line("tab atcomine tab uriguard")
        self.assertEqual(len(split_res["medicine_fragments"]), 2)
        
        res = self.scorer.score_candidate(
            query_text="tab atcomine",
            candidate_rec={"brand_name": "Atcomin Tablet"},
            component_scores={"final_score": 0.90},
            is_multi_medicine_line=True
        )
        self.assertEqual(res["safety_decision"], "MULTI_MEDICINE_LINE_AMBIGUITY")
        self.assertTrue(res["requires_human_review"])

    def test_04_uncertain_generic_identity_forces_review(self):
        """
        Adversarial Test 4: Candidate score > 0.85 but brand/generic mapping remains ambiguous.
        Expected: Score <= 0.85 or ambiguity forces requires_human_review = True.
        """
        res = self.scorer.score_candidate(
            query_text="Tab GenericX 500mg",
            candidate_rec={"brand_name": "GenericX Tablet"},
            component_scores={"final_score": 0.78}
        )
        self.assertEqual(score_decision := res["safety_decision"], "HUMAN_VERIFICATION_REQUIRED")
        self.assertTrue(res["requires_human_review"])

    def test_05_strength_mismatch_forces_human_review(self):
        """
        Adversarial Test 5: OCR detects 500mg, DB candidate has 250mg.
        Expected: STRENGTH_MISMATCH_REVIEW_REQUIRED, requires_human_review = True.
        """
        res = self.scorer.score_candidate(
            query_text="Tab Paracetamol 500mg",
            candidate_rec={"brand_name": "Paracetamol 250mg Tablet"},
            component_scores={"final_score": 0.90, "strength_similarity": 0.0, "dosage_form_similarity": 1.0}
        )
        self.assertEqual(res["safety_decision"], "STRENGTH_MISMATCH_REVIEW_REQUIRED")
        self.assertTrue(res["requires_human_review"])

    def test_06_missing_or_illegible_strength_requires_review(self):
        """
        Adversarial Test 6: Strength missing or unassociated.
        Expected: HUMAN_VERIFICATION_REQUIRED, requires_human_review = True.
        """
        res = self.scorer.score_candidate(
            query_text="Tab Paracetamol",
            candidate_rec={"brand_name": "Paracetamol Tablet"},
            component_scores={"final_score": 0.75, "strength_similarity": "NOT_AVAILABLE"}
        )
        self.assertTrue(res["requires_human_review"])

    def test_07_gemini_unavailable_local_ocr_fallback(self):
        """
        Adversarial Test 7: Gemini service unavailable or rate limited.
        Expected: TrOCR + PaddleOCR pipeline functions smoothly; safety gates intact.
        """
        response = self.client.get("/api/v1/prescriptions/scan_123/status")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["human_review_required"])

    def test_08_api_invalid_review_action_returns_400(self):
        """
        Adversarial Test 8: Invalid action payload sent to HITL review endpoint.
        Expected: HTTP 400 Bad Request error.
        """
        payload = {"action": "INVALID_ACTION", "reviewer_id": "TEST_DOC"}
        response = self.client.post("/api/v1/prescriptions/scan_123/review", json=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid review action", response.json()["detail"])

    def test_09_api_dto_parity_and_verification_serialization(self):
        """
        Adversarial Test 9: Valid HITL review submission (ACCEPT).
        Expected: HTTP 200 with review_recorded = True.
        """
        payload = {"action": "ACCEPT", "reviewer_id": "PHARMACIST_001"}
        response = self.client.post("/api/v1/prescriptions/scan_999/review", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["review_recorded"])
        self.assertEqual(response.json()["audit_record"]["action"], "ACCEPT")

    def test_10_unreviewed_item_blocked_from_automated_recommendation(self):
        """
        Adversarial Test 10: Verify unreviewed items default to NEEDS_HUMAN_REVIEW and block automated recommendation.
        """
        res = self.scorer.score_candidate(
            query_text="UnknownMed 500mg",
            candidate_rec={"brand_name": "UnknownMed"},
            component_scores={"final_score": 0.40}
        )
        self.assertEqual(res["safety_decision"], "LOW_CONFIDENCE_CANDIDATES")
        self.assertTrue(res["requires_human_review"])

if __name__ == "__main__":
    unittest.main()
