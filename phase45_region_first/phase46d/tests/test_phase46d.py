"""
Unit & Integration Test Suite for Phase 46D Medicine Evidence Discovery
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

class TestPhase46D(unittest.TestCase):
    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_v1_and_v2_manifests_unchanged(self):
        v1_path = "phase45_region_first/phase46a/data/manifests/normalized_medicine_kb.csv"
        v2_path = "phase45_region_first/phase46c/data/manifests/normalized_medicine_kb_v2.csv"
        self.assertTrue(os.path.exists(v1_path))
        self.assertTrue(os.path.exists(v2_path))
        self.assertEqual(len(pd.read_csv(v1_path)), 30)
        self.assertEqual(len(pd.read_csv(v2_path)), 30)

    def test_no_fabricated_enrichment_null_handling(self):
        enriched_p = "phase45_region_first/phase46d/data/manifests/evidence_enriched_medicine_kb.csv"
        self.assertTrue(os.path.exists(enriched_p))
        df = pd.read_csv(enriched_p)
        for _, row in df.iterrows():
            self.assertTrue(pd.isna(row["strength"]) or row["strength"] == "")
            self.assertTrue(pd.isna(row["price"]) or row["price"] == "")
            self.assertFalse(row["equivalence_ready"])
            self.assertFalse(row["price_comparison_ready"])

if __name__ == "__main__":
    unittest.main()
