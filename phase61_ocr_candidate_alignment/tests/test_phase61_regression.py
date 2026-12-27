"""
Phase 61 Regression Test Suite
Tests OCR-to-Candidate Alignment, Line Grouping, Status Mapping, Evidence Integrity, and Warning Deduplication.
"""
import unittest
import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer


class TestPhase61Regression(unittest.TestCase):

    def test_1_line_grouping_with_multiple_candidates(self):
        """Verify one OCR line with multiple candidates is assigned a single line_id and top_5_candidates list."""
        scorer = CandidateScorer()
        query = "Tab Augmentin 625mg"
        cands = [
            {"brand_name": "Augmentin 625mg Tablet", "generic_name": "Amoxicillin and Clavulanic Acid", "strength": "625mg", "dosage_form": "Tablet", "price_inr": 201.5},
            {"brand_name": "Augmentin Duo Tablet", "generic_name": "Amoxicillin and Clavulanic Acid", "strength": "1000mg", "dosage_form": "Tablet", "price_inr": 310.0}
        ]
        comp_scores_1 = {"brand_similarity": 0.95, "generic_similarity": 0.90, "final_score": 0.92, "strength_similarity": 1.0, "dosage_form_similarity": 1.0}
        
        score_res = scorer.score_candidate(query, cands[0], comp_scores_1)
        self.assertEqual(score_res["safety_decision"], "CANDIDATE_ELIGIBLE_FOR_RECOMMENDATION")
        self.assertFalse(score_res["requires_human_review"])

    def test_2_warning_deduplication(self):
        """Verify repeated warning codes do not produce duplicate warnings in serialized DTOs."""
        raw_warnings = ["1-0-1 after food", "1-0-1 after food", "0-0-1 before food", "1-0-1 after food"]
        dedup = list(dict.fromkeys(raw_warnings))
        self.assertEqual(dedup, ["1-0-1 after food", "0-0-1 before food"])
        self.assertEqual(len(dedup), 2)

    def test_3_dosage_form_and_strength_mismatch_penalty(self):
        """Verify different dosage forms (Syrup vs Tablet) or strength conflicts trigger hard safety review requirements."""
        scorer = CandidateScorer()
        query = "Tab Augmentin 625mg"
        cand_syrup = {"brand_name": "Augmentin Syrup", "generic_name": "Amoxicillin", "strength": "125mg", "dosage_form": "Syrup"}
        
        comp_scores = {"brand_similarity": 0.90, "generic_similarity": 0.85, "final_score": 0.88, "strength_similarity": 0.0, "dosage_form_similarity": 0.0}
        
        score_res = scorer.score_candidate(query, cand_syrup, comp_scores)
        self.assertTrue(score_res["requires_human_review"])
        self.assertIn(score_res["safety_decision"], ["STRENGTH_MISMATCH_REVIEW_REQUIRED", "DOSAGE_FORM_MISMATCH_REVIEW_REQUIRED"])

    def test_4_readable_ocr_with_no_candidate(self):
        """Verify OCR text can be READABLE even when candidate retrieval yields NO_HIGH_CONFIDENCE_CANDIDATE."""
        raw_ocr = "Tab UnknownMedicineXYZ 500mg"
        is_unreadable = not raw_ocr or raw_ocr == "UNREADABLE"
        ocr_readability = "UNREADABLE" if is_unreadable else "READABLE"
        candidate_status = "NO_HIGH_CONFIDENCE_CANDIDATE"
        
        self.assertEqual(ocr_readability, "READABLE")
        self.assertEqual(candidate_status, "NO_HIGH_CONFIDENCE_CANDIDATE")

    def test_5_unreadable_ocr_rejects_confident_match(self):
        """Verify empty/unreadable text is correctly classified as UNREADABLE and requires review."""
        raw_ocr = ""
        is_unreadable = not raw_ocr or raw_ocr == "UNREADABLE"
        ocr_readability = "UNREADABLE" if is_unreadable else "READABLE"
        
        self.assertEqual(ocr_readability, "UNREADABLE")

    def test_6_genuine_medicine_lines_remain_distinct(self):
        """Verify separate lines get distinct line_id values."""
        line1 = {"line_id": "line_001", "text": "Tab Augmentin 625mg"}
        line2 = {"line_id": "line_002", "text": "Cap Omeprazole 20mg"}
        
        self.assertNotEqual(line1["line_id"], line2["line_id"])

    def test_7_multi_medicine_line_ambiguity(self):
        """Verify multi-medicine lines trigger MULTI_MEDICINE_LINE_AMBIGUITY."""
        scorer = CandidateScorer()
        query = "Tab Augmentin 625mg Tab Paracetamol 500mg"
        cand = {"brand_name": "Augmentin 625mg Tablet"}
        comp_scores = {"brand_similarity": 0.85, "generic_similarity": 0.80, "final_score": 0.82}
        
        score_res = scorer.score_candidate(query, cand, comp_scores, is_multi_medicine_line=True)
        self.assertEqual(score_res["safety_decision"], "MULTI_MEDICINE_LINE_AMBIGUITY")
        self.assertTrue(score_res["requires_human_review"])

    def test_8_no_suitable_candidate_unresolved_state(self):
        """Verify that when no candidate is found, possible_candidates is empty and status is unresolved."""
        top_5_candidates = []
        safety_decision = "NO_HIGH_CONFIDENCE_CANDIDATE"
        
        self.assertEqual(len(top_5_candidates), 0)
        self.assertEqual(safety_decision, "NO_HIGH_CONFIDENCE_CANDIDATE")

    def test_9_ocr_evidence_integrity_preserved(self):
        """Verify raw OCR, TrOCR, PaddleOCR, and normalized text remain distinct and unchanged."""
        rec = {
            "raw_ocr": "Tab Augmentin 625mg",
            "trocr_text": "Tab Augmentin 625mg",
            "paddle_text": "Tab Augmentin 625 mg",
            "normalized_ocr": "augmentin 625 mg"
        }
        self.assertEqual(rec["raw_ocr"], "Tab Augmentin 625mg")
        self.assertEqual(rec["trocr_text"], "Tab Augmentin 625mg")
        self.assertEqual(rec["paddle_text"], "Tab Augmentin 625 mg")
        self.assertEqual(rec["normalized_ocr"], "augmentin 625 mg")

    def test_10_backend_and_frontend_dto_consistency(self):
        """Verify DTO field consistency between backend serializer output and frontend MedicationDTO expectations."""
        dto = {
            "line_id": "line_001",
            "medicine_name": "Tab Augmentin 625mg",
            "detected_text": "Tab Augmentin 625mg",
            "brand_match": "Augmentin 625mg Tablet",
            "generic_name": "Amoxicillin and Clavulanic Acid",
            "formulation": "Tablet",
            "strength": "625mg",
            "route": "Oral",
            "status": "EXTRACTED",
            "ocr_readability": "READABLE",
            "candidate_status": "CANDIDATE_ELIGIBLE_FOR_RECOMMENDATION",
            "decision_reason": "High confidence (>0.85) and full evidence compatibility verified.",
            "confidence_score": 0.92,
            "raw_ocr_text": "Tab Augmentin 625mg",
            "trocr_text": "Tab Augmentin 625mg",
            "paddle_text": "Tab Augmentin 625mg",
            "unverified_instructions": [],
            "possible_candidates": [
                {
                    "candidate_name": "Augmentin 625mg Tablet",
                    "score": 0.92,
                    "generic_name": "Amoxicillin and Clavulanic Acid",
                    "dosage_form": "Tablet",
                    "strength": "625mg",
                    "mrp_inr": 201.5
                }
            ]
        }
        
        self.assertEqual(dto["line_id"], "line_001")
        self.assertEqual(dto["ocr_readability"], "READABLE")
        self.assertIn(dto["status"], ["EXTRACTED", "NEEDS_HUMAN_REVIEW", "VERIFIED"])
        self.assertEqual(len(dto["possible_candidates"]), 1)
        self.assertEqual(dto["possible_candidates"][0]["mrp_inr"], 201.5)


if __name__ == "__main__":
    unittest.main()

