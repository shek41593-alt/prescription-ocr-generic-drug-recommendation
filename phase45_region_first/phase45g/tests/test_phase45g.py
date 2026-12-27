"""
Comprehensive Unit & Integration Test Suite for Phase 45G
"""
import unittest
import os
import hashlib
import pandas as pd
from phase45_region_first.phase45g.retrieval.retrieval_scoring import StrengthCompositionAwareRetriever

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase45G(unittest.TestCase):
    def test_protected_trocr_checkpoint_unchanged(self):
        best_path = r'E:\Trocr\best'
        self.assertTrue(os.path.exists(best_path))
        hash_file = 'phase45_region_first/phase45g/data/manifests/protected_model_hash.txt'
        self.assertTrue(os.path.exists(hash_file))
        with open(hash_file) as f:
            expected_hash = f.read().strip()
        current_hash = get_dir_hash(best_path)
        self.assertEqual(current_hash, expected_hash)

    def test_locked_test_set_unmodified(self):
        test_path = 'phase44a_training_package/manifests/test_manifest_locked.csv'
        self.assertTrue(os.path.exists(test_path))
        df = pd.read_csv(test_path)
        self.assertEqual(len(df), 17)

    def test_strength_mismatch_rejection(self):
        retriever = StrengthCompositionAwareRetriever()
        res = retriever.retrieve_with_strength_validation(
            ocr_candidate="Augmentin 625 mg",
            base_match={"matched_name": "Augmentin 375 mg", "similarity": 0.88}
        )
        self.assertTrue(res["is_strength_mismatch"])
        self.assertEqual(res["verification_status"], "STRENGTH_MISMATCH_REVIEW_REQUIRED")

    def test_strength_match_acceptance(self):
        retriever = StrengthCompositionAwareRetriever()
        res = retriever.retrieve_with_strength_validation(
            ocr_candidate="Augmentin 625 mg",
            base_match={"matched_name": "Augmentin 625 mg", "similarity": 0.95}
        )
        self.assertFalse(res["is_strength_mismatch"])
        self.assertEqual(res["verification_status"], "ACCEPT")

if __name__ == "__main__":
    unittest.main()
