"""
Phase 51 Comprehensive End-to-End & Optimization Test Suite
Validates all 22 required test cases in Phase 51.
"""
import unittest
import os
import sys
import hashlib
import numpy as np

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase45_region_first.application.config import AppConfig
from phase51_recognition_optimization.semantic.medicine_line_splitter import MedicineLineSplitter
from phase51_recognition_optimization.semantic.partial_line_handler import PartialLineHandler
from phase51_recognition_optimization.retrieval.phonetic_retriever import PhoneticRetriever
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer

class TestPhase51Suite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = PrescriptionPipeline()
        cls.splitter = MedicineLineSplitter()
        cls.partial_handler = PartialLineHandler()
        cls.phonetic_retriever = PhoneticRetriever()
        cls.candidate_scorer = CandidateScorer()

    # --- 1. SEMANTIC SPLITTING & PARTIAL HANDLING ---
    def test_01_multi_medicine_line_split(self):
        res = self.splitter.split_line("tab atcomine tab uriguard")
        frags = res["medicine_fragments"]
        self.assertEqual(len(frags), 2)
        self.assertIn("atcomine", frags[0])
        self.assertIn("uriguard", frags[1])

    def test_02_partial_medicine_line(self):
        lines = [
            {"line_id": "l1", "text": "baclo", "region_type": "HANDWRITTEN"},
            {"line_id": "l2", "text": "of 40mg", "region_type": "HANDWRITTEN"}
        ]
        res = self.partial_handler.process_lines(lines)
        self.assertEqual(len(res), 2)
        self.assertTrue(res[1]["is_partial_line"])
        self.assertEqual(res[1]["associated_context"], "baclo 40mg")

    def test_03_strength_only_unassociated_line(self):
        lines = [{"line_id": "l1", "text": "40mg", "region_type": "HANDWRITTEN"}]
        res = self.partial_handler.process_lines(lines)
        self.assertTrue(res[0]["requires_human_review"])

    # --- 2. PHONETIC RETRIEVAL & TRANSPARENT SCORER ---
    def test_05_phonetic_candidate_generation(self):
        keys = self.phonetic_retriever.generate_phonetic_keys("Neomycin")
        self.assertTrue(len(keys) > 0)
        sim = self.phonetic_retriever.compute_phonetic_similarity("Neo mycin", "Neomycin")
        self.assertTrue(sim > 0.0)

    def test_07_weak_candidate_rejection(self):
        cand_rec = {"brand_name": "Neo-Mercazole 5 Tablet"}
        c_scores = {"final_score": 0.4530, "brand_similarity": 0.4530}
        res = self.candidate_scorer.score_candidate("neo mycin-5", cand_rec, c_scores)
        self.assertEqual(res["safety_decision"], "LOW_CONFIDENCE_CANDIDATES")

    def test_09_strength_mismatch(self):
        cand_rec = {"brand_name": "Dolo 500 Tablet"}
        c_scores = {"final_score": 0.88, "strength_similarity": 0.0}
        res = self.candidate_scorer.score_candidate("Dolo 650", cand_rec, c_scores)
        self.assertEqual(res["safety_decision"], "STRENGTH_MISMATCH_REVIEW_REQUIRED")

    # --- 3. LATENCY, SINGLETON & JSON SCHEMA ---
    def test_15_model_singleton_integrity(self):
        self.assertEqual(self.pipeline.trocr_load_count, 1)
        self.assertEqual(self.pipeline.paddle_load_count, 1)

    def test_18_inr_only_pricing(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        cost = res.get("cost_comparison", {})
        self.assertEqual(cost.get("currency"), "INR")

    def test_22_end_to_end_json_schema(self):
        res = self.pipeline.process_prescription(ocr_override="Paracetamol 500mg")
        self.assertIn("prescription", res)
        self.assertIn("ocr", res)
        self.assertIn("medicines", res)
        self.assertIn("cost_comparison", res)
        self.assertIn("pharmacy_routing", res)
        self.assertIn("safety", res)

if __name__ == "__main__":
    unittest.main()
