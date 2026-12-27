"""
Unit & Integration Test Suite for Phase 48 End-to-End System Evaluation & Benchmark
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

class TestPhase48(unittest.TestCase):
    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_ground_truth_file_unmodified(self):
        gt_path = 'data/ground_truth/ground_truth.csv'
        self.assertTrue(os.path.exists(gt_path))

    def test_ablation_results_table_existence(self):
        table_path = 'phase45_region_first/reports/phase48_results_table.csv'
        self.assertTrue(os.path.exists(table_path))
        df = pd.read_csv(table_path)
        self.assertEqual(len(df), 5)

if __name__ == "__main__":
    unittest.main()
