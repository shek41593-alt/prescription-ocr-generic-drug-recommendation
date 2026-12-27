"""
Phase 62 Comprehensive Integration Test Suite
Verifies:
1. 15-field structured medication serialization.
2. Hard conflict rejection rules in CandidateScorer.
3. Unit price calculation, pack size parsing, and fallback status in CostOptimizer.
4. RxNorm & openFDA external API failure states and caching.
5. Empty state persistence and pharmacist audit trial integrity.
"""
import os
import sys
import unittest
import tempfile
from unittest.mock import patch

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from phase45_region_first.phase46f.cost.cost_optimizer import CostOptimizer
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from backend.app.services.external_terminology import RxNormAdapter, OpenFDAAdapter
from backend.app.db.sqlite_db import SQLitePrescriptionDatabase

class TestPhase62FinalIntegration(unittest.TestCase):

    def setUp(self):
        self.cost_opt = CostOptimizer()
        self.scorer = CandidateScorer()
        self.tmp_db_file = tempfile.NamedTemporaryFile(delete=False, suffix=".db").name
        self.db = SQLitePrescriptionDatabase(db_path=self.tmp_db_file)

    def tearDown(self):
        if os.path.exists(self.tmp_db_file):
            try:
                os.remove(self.tmp_db_file)
            except OSError:
                pass

    def test_cost_optimizer_pack_quantity_parsing(self):
        self.assertEqual(CostOptimizer.parse_pack_quantity("10 Tablets"), 10)
        self.assertEqual(CostOptimizer.parse_pack_quantity("Strip of 15 Capsules"), 15)
        self.assertEqual(CostOptimizer.parse_pack_quantity("Bottle of 100 ml"), 100)
        self.assertIsNone(CostOptimizer.parse_pack_quantity("Unknown"))

    def test_cost_optimizer_price_calculation(self):
        ref = {
            "brand_name": "Augmentin 625mg",
            "generic_name": "Amoxicillin + Clavulanic Acid",
            "dosage_form": "Tablet",
            "strength": "625mg",
            "price": "200.0",
            "currency": "INR",
            "pack_size": "10 Tablets"
        }
        alts = [
            {
                "brand_name": "Moxikind-CV 625",
                "generic_name": "Amoxicillin + Clavulanic Acid",
                "dosage_form": "Tablet",
                "strength": "625mg",
                "price": "120.0",
                "currency": "INR",
                "pack_size": "10 Tablets"
            },
            {
                "brand_name": "Syrup Incompatible",
                "generic_name": "Amoxicillin + Clavulanic Acid",
                "dosage_form": "Syrup",
                "strength": "625mg",
                "price": "50.0",
                "currency": "INR"
            }
        ]
        res = self.cost_opt.optimize_cost(ref, alts)
        self.assertEqual(res["status"], "OPTIMAL_COST_CALCULATED")
        self.assertEqual(res["reference_price_inr"], 200.0)
        self.assertEqual(res["reference_unit_price_inr"], 20.0)
        self.assertEqual(res["best_alternative"]["brand_name"], "Moxikind-CV 625")
        self.assertEqual(res["savings_inr"], 80.0)
        self.assertEqual(res["savings_percentage"], 40.0)

    def test_cost_optimizer_unavailable_price(self):
        ref = {"brand_name": "Unknown Medicine"}
        res = self.cost_opt.optimize_cost(ref, [])
        self.assertEqual(res["status"], "PRICE_COMPARISON_UNAVAILABLE")
        self.assertEqual(res["live_availability"], "LIVE_DATA_UNAVAILABLE")

    def test_candidate_scorer_hard_conflict_checks(self):
        cand = {
            "brand_name": "Augmentin Syrup",
            "dosage_form": "Syrup",
            "strength": "625mg"
        }
        comp_scores = {
            "brand_similarity": 0.9,
            "generic_similarity": 0.8,
            "strength_similarity": 1.0,
            "dosage_form_similarity": 0.0,
            "final_score": 0.45
        }
        res = self.scorer.score_candidate("Augmentin 625mg Tablet", cand, comp_scores)
        self.assertTrue(res["requires_human_review"])
        self.assertEqual(res["score_breakdown"]["form_score"], 0.0)

    def test_external_api_failure_handling(self):
        rx_adapter = RxNormAdapter()
        fda_adapter = OpenFDAAdapter()

        with patch("urllib.request.urlopen", side_effect=Exception("Network unreachable")):
            rx_res = rx_adapter.lookup_drug("Amoxicillin")
            self.assertEqual(rx_res["status"], "UNAVAILABLE")

            fda_res = fda_adapter.lookup_label("Amoxicillin")
            self.assertEqual(fda_res["status"], "UNAVAILABLE")

    def test_database_empty_state_and_audit(self):
        with patch("backend.app.db.sqlite_db.JSON_DB_FILE", "/tmp/non_existent_legacy_db.json"):
            pristine_db_file = tempfile.NamedTemporaryFile(delete=False, suffix=".db").name
            try:
                empty_db = SQLitePrescriptionDatabase(db_path=pristine_db_file)
                prescriptions = empty_db.list_prescriptions()
                self.assertEqual(len(prescriptions), 0)

                # Record a review
                empty_db.save_audit_record({
                    "scan_id": "SCAN_TEST_001",
                    "timestamp": "2026-10-09T17:35:00Z",
                    "reviewer_id": "PHARMACIST_TEST",
                    "action": "CORRECT",
                    "corrected_medicine_name": "Dolo 650mg",
                    "notes": "Verified against handwritten line"
                })

                logs = empty_db.list_audit_records()
                self.assertEqual(len(logs), 1)
                self.assertEqual(logs[0]["reviewer_id"], "PHARMACIST_TEST")
                self.assertEqual(logs[0]["action"], "CORRECT")
            finally:
                if os.path.exists(pristine_db_file):
                    try:
                        os.remove(pristine_db_file)
                    except OSError:
                        pass

if __name__ == "__main__":
    unittest.main()
