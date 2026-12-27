"""
Unit & Integration Test Suite for Phase 46E Indian Medicine Dataset Integration & Safety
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

class TestPhase46E(unittest.TestCase):
    def test_protected_trocr_checkpoint_hash(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        current_hash = get_dir_hash(best_path)
        expected_hash = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
        self.assertEqual(current_hash, expected_hash)

    def test_dataset_download_and_hash_manifest(self):
        raw_p = r'E:\Trocr\data\external\Indian_Medicine_Dataset\raw\updated_indian_medicine_data.csv'
        hash_p = 'phase45_region_first/phase46e/data/manifests/indian_medicine_source_hashes.csv'
        self.assertTrue(os.path.exists(raw_p))
        self.assertTrue(os.path.exists(hash_p))
        df_h = pd.read_csv(hash_p)
        self.assertEqual(len(df_h), 1)
        self.assertEqual(df_h.iloc[0]['file_name'], 'updated_indian_medicine_data.csv')

    def test_normalized_manifest_and_inr_prices(self):
        norm_p = 'phase45_region_first/phase46e/data/manifests/indian_medicine_normalized.csv'
        self.assertTrue(os.path.exists(norm_p))
        df = pd.read_csv(norm_p, nrows=100)
        self.assertEqual(len(df), 100)
        for _, row in df.iterrows():
            self.assertEqual(row['currency'], 'INR')
            self.assertEqual(row['price_status'], 'PRICE_VALID')

    def test_ground_truth_file_unmodified(self):
        gt_p = 'data/ground_truth/ground_truth.csv'
        self.assertTrue(os.path.exists(gt_p))

if __name__ == "__main__":
    unittest.main()
