"""
Unit & Integration Test Suite for Phase 46F Generic Substitution & Cost Optimization
"""
import unittest
import os
import hashlib
import json
import pandas as pd
from phase45_region_first.phase46f.retrieval.medicine_index import MedicineIndex
from phase45_region_first.phase46f.recommendation.composition_validator import CompositionValidator
from phase45_region_first.phase46f.recommendation.generic_substitution_engine import GenericSubstitutionEngine
from phase45_region_first.phase46f.cost.cost_optimizer import CostOptimizer
from phase45_region_first.phase46f.pharmacy.pharmacy_router import PharmacyRouter

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase46F(unittest.TestCase):
    def setUp(self):
        self.index = MedicineIndex()
        self.sub_engine = GenericSubstitutionEngine(self.index)
        self.cost_opt = CostOptimizer()
        self.router = PharmacyRouter()

    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_kb_loaded_and_retrieval(self):
        res = self.index.search_medicine("Dolo", top_k=3)
        self.assertGreater(len(res), 0)
        self.assertIn("Dolo", res[0]["brand_name"])

    def test_composition_mismatch_rejection(self):
        val = CompositionValidator()
        res = val.validate("Amoxicillin 500 mg", "Paracetamol 500 mg")
        self.assertFalse(res["is_compatible"])

    def test_inr_only_cost_optimization(self):
        ref = {"price": 100.0, "currency": "INR"}
        alts = [{"price": 60.0, "currency": "INR"}, {"price": 50.0, "currency": "USD"}]
        res = self.cost_opt.optimize_cost(ref, alts)
        self.assertEqual(res["status"], "OPTIMAL_COST_CALCULATED")
        self.assertEqual(res["alternative_price_inr"], 60.0)
        self.assertEqual(res["savings_inr"], 40.0)

    def test_pharmacy_router_unconnected_handling(self):
        res = self.router.route_order("med_001", user_location={"city": "Mumbai"})
        self.assertEqual(res["status"], "PHARMACY_AVAILABILITY_UNAVAILABLE")

if __name__ == "__main__":
    unittest.main()
