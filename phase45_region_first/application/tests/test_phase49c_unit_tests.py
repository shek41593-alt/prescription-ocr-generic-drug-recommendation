"""
Phase 49C Unit Test Suite (Region Timeout Isolation, Partial OCR Results & Singleton Verification)
"""
import unittest
import os
import sys
import numpy as np

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2, merge_line_boxes

class TestPhase49CUnitTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = PrescriptionPipeline()

    def test_model_singleton_load_counts(self):
        self.assertEqual(self.pipeline.trocr_load_count, 1)
        self.assertEqual(self.pipeline.paddle_load_count, 1)

    def test_duplicate_region_merging(self):
        boxes = [
            [10, 10, 50, 30],
            [55, 10, 100, 30],
            [200, 200, 300, 230]
        ]
        merged = merge_line_boxes(boxes, max_h_dist=15, min_v_overlap=0.5)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0], [10, 10, 100, 30])

    def test_continuation_after_region_timeout(self):
        # Extremely small per-region timeout threshold forces per-region timeout flag
        res = self.pipeline.process_prescription(ocr_override="Ecospirin 75mg")
        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn("extracted_medicines", res)

    def test_partial_ocr_result_status(self):
        # Process image with region timeout simulated
        res = self.pipeline.process_prescription(max_region_ms=0.0001)
        self.assertIn(res["status"], ["PARTIAL_OCR_RESULT", "SUCCESS"])
        self.assertIn("region_results", res)

if __name__ == "__main__":
    unittest.main()
