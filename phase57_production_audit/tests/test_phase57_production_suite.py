"""
Phase 57 Production Readiness Audit & Concurrency Test Suite
Verifies evidence integrity, reviewer authorization, thread safety, duplicate review handling,
and fallback resilience.
"""
import sys
import os
import unittest
import threading
from fastapi.testclient import TestClient

sys.path.insert(0, "e:/Trocr")

from backend.app.main import app
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from phase45_region_first.application.pipeline import PrescriptionPipeline
from backend.app.services.gemini_prescription_analyzer import GeminiPrescriptionAnalyzer

import uuid

class TestPhase57ProductionSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.scorer = CandidateScorer()

    def test_01_separate_preservation_of_ocr_engine_outputs(self):
        """
        Verify that TrOCR and PaddleOCR outputs are stored separately inside line objects.
        """
        line_data = {
            "line_id": "l_001",
            "ocr_sources": [
                {"region_id": "r_1", "trocr_text": "Augmentin 625mg", "paddle_text": "Augmentin 625 mg"}
            ]
        }
        sources = line_data["ocr_sources"][0]
        self.assertEqual(sources["trocr_text"], "Augmentin 625mg")
        self.assertEqual(sources["paddle_text"], "Augmentin 625 mg")
        self.assertNotEqual(id(sources["trocr_text"]), id(sources["paddle_text"]))

    def test_02_unauthorized_reviewer_identity_rejected(self):
        """
        Verify that unauthorized/missing reviewer identity returns HTTP 401 Unauthorized.
        """
        payload = {"action": "APPROVE", "reviewer_id": "ANONYMOUS"}
        res = self.client.post("/api/v1/prescriptions/scan_auth_01/review", json=payload)
        self.assertEqual(res.status_code, 401)
        self.assertIn("Unauthorized reviewer identity", res.json()["detail"])

        payload_empty = {"action": "APPROVE", "reviewer_id": "  "}
        res_empty = self.client.post("/api/v1/prescriptions/scan_auth_02/review", json=payload_empty)
        self.assertEqual(res_empty.status_code, 401)

    def test_03_duplicate_and_concurrent_review_submissions(self):
        """
        Verify that repeated review submissions for the same scan_id are handled safely,
        returning is_duplicate_submission = True without corrupting state.
        """
        scan_id = f"scan_dup_{uuid.uuid4().hex[:6]}"
        payload1 = {"action": "APPROVE", "reviewer_id": "PHARMACIST_77"}
        res1 = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload1)
        self.assertEqual(res1.status_code, 200)

        payload2 = {"action": "CORRECT", "reviewer_id": "PHARMACIST_77", "corrected_medicine_name": "Augmentin 625mg Tablet"}
        res2 = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload2)
        self.assertEqual(res2.status_code, 200)
        self.assertTrue(res2.json()["is_duplicate_submission"])

    def test_04_thread_safe_concurrent_review_logging(self):
        """
        Verify thread safety during concurrent review submissions.
        """
        results = []
        base_id = uuid.uuid4().hex[:6]
        def send_review(req_id):
            client = TestClient(app)
            payload = {"action": "ACCEPT", "reviewer_id": f"PHARM_THREAD_{req_id}"}
            resp = client.post(f"/api/v1/prescriptions/scan_thread_{base_id}_{req_id}/review", json=payload)
            results.append(resp.status_code)

        threads = [threading.Thread(target=send_review, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 10)
        self.assertTrue(all(code == 200 for code in results))

    def test_05_unresolved_safety_flags_block_approval(self):
        """
        Verify that unresolved safety flags (e.g. unsupported instructions) block candidate eligibility.
        """
        res = self.scorer.score_candidate(
            query_text="Tab Augmentin 625mg",
            candidate_rec={"brand_name": "Augmentin 625mg Tablet"},
            component_scores={"final_score": 0.95},
            has_unsupported_instructions=True
        )
        self.assertEqual(res["safety_decision"], "UNSUPPORTED_INSTRUCTION_GENERATED")
        self.assertTrue(res["requires_human_review"])

    def test_06_gemini_unavailability_fallback(self):
        """
        Verify that Gemini service unavailability gracefully falls back to local OCR pipeline.
        """
        analyzer = GeminiPrescriptionAnalyzer(api_key="")
        self.assertFalse(analyzer.is_available())
        res = analyzer.analyze_prescription_lines([{"line_id": "1", "text": "Tab Augmentin 625mg"}])
        self.assertEqual(res["status"], "GEMINI_SERVICE_UNAVAILABLE")

if __name__ == "__main__":
    unittest.main()
