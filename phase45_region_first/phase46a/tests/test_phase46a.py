"""
Unit & Integration Test Suite for Phase 46A Medicine Knowledge Base Normalization & Safety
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

class TestPhase46A(unittest.TestCase):
    def test_protected_model_integrity_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_normalized_medicine_kb_manifest(self):
        kb_path = "phase45_region_first/phase46a/data/manifests/normalized_medicine_kb.csv"
        self.assertTrue(os.path.exists(kb_path))
        df = pd.read_csv(kb_path)
        self.assertEqual(len(df), 30)
        self.assertIn("brand_name", df.columns)
        self.assertIn("generic_name", df.columns)
        self.assertIn("record_quality", df.columns)

    def test_no_fabricated_prices(self):
        kb_path = "phase45_region_first/phase46a/data/manifests/normalized_medicine_kb.csv"
        df = pd.read_csv(kb_path)
        # Verify no fake numerical prices exist
        for price in df["price"]:
            self.assertEqual(price, "PRICE_DATA_UNAVAILABLE")

if __name__ == "__main__":
    unittest.main()
