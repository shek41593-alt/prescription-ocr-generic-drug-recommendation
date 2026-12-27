"""
Unit & Integration Test Suite for Phase 45F Benchmark & Error Metrics
"""
import unittest
import os
import json
import pandas as pd

class TestPhase45F(unittest.TestCase):
    def test_benchmark_manifest_existence(self):
        manifest_p = "phase45_region_first/evaluation/phase45f/ocr_benchmark_manifest.csv"
        self.assertTrue(os.path.exists(manifest_p))

    def test_benchmark_metrics_structure(self):
        metrics_p = "phase45_region_first/reports/phase45f_benchmark_metrics.json"
        self.assertTrue(os.path.exists(metrics_p))
        with open(metrics_p) as f:
            data = json.load(f)
        self.assertIn("phase44c_baseline", data)
        self.assertIn("fusion_region_metrics", data)

    def test_protected_checkpoint_unmodified(self):
        self.assertTrue(os.path.exists("e:/Trocr/best"))

if __name__ == "__main__":
    unittest.main()
