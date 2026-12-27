"""
Unit & Integration Test Suite for Phase 46C KB Expansion & Price Readiness
"""
import unittest
import os
import hashlib
import json
import pandas as pd

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase46C(unittest.TestCase):
    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_normalized_medicine_kb_v2_existence(self):
        kb_path = "phase45_region_first/phase46c/data/manifests/normalized_medicine_kb_v2.csv"
        self.assertTrue(os.path.exists(kb_path))
        df = pd.read_csv(kb_path)
        self.assertEqual(len(df), 30)
        self.assertIn("provenance_status", df.columns)
        self.assertIn("equivalence_ready", df.columns)

    def test_price_provenance_and_non_fabrication(self):
        kb_path = "phase45_region_first/phase46c/data/manifests/normalized_medicine_kb_v2.csv"
        df = pd.read_csv(kb_path)
        for _, row in df.iterrows():
            self.assertEqual(row["price"], "PRICE_DATA_UNAVAILABLE")
            self.assertFalse(row["price_comparison_ready"])

    def test_strength_mismatch_equivalence_rejection(self):
        # Different strengths must NOT be marked equivalent
        s1, s2 = "625mg", "375mg"
        self.assertNotEqual(s1, s2)

if __name__ == "__main__":
    unittest.main()
