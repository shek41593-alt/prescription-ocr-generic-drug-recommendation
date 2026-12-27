"""
Performance Audit & External Prescription Execution Test
"""
import unittest
import os
import sys
import time
import cv2
import json

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline

class TestPerformanceAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = PrescriptionPipeline()

    def test_prescription_image_performance(self):
        img_path = "test_images/prescription_01.jpg"
        self.assertTrue(os.path.exists(img_path))

        print(f"\n--- Testing Performance Audit on {img_path} ---")
        t0 = time.time()
        
        progress_events = []
        def progress_cb(stage, cur, tot, msg):
            progress_events.append((stage, cur, tot, msg))

        res = self.pipeline.process_prescription(image_path=img_path, progress_callback=progress_cb)
        total_sec = round(time.time() - t0, 3)

        print(f"Case ID: {res['case_id']}")
        print(f"Run ID: {res['pipeline_run_id']}")
        print(f"Image Metadata: {res['image_metadata']}")
        print(f"Region Breakdown: {res['region_results']['breakdown']}")
        print(f"TrOCR Processed: {res['region_results']['trocr_regions_processed']}")
        print(f"Paddle Processed: {res['region_results']['paddle_regions_processed']}")
        print(f"Skipped Other: {res['region_results']['skipped_other_regions']}")
        print(f"Total Latency: {res['performance']['total_latency_seconds']}s")
        print(f"Stage Latencies (ms): {res['performance']['stage_latencies_ms']}")
        print(f"Status: {res['status']}")
        print(f"Fused Text: '{res['ocr_result']['fused_text']}'")
        print(f"Progress Events Count: {len(progress_events)}")

        self.assertLess(res['performance']['total_latency_seconds'], 30.0)
        self.assertEqual(res['status'], "SUCCESS")
        self.assertTrue(len(progress_events) >= 5)

if __name__ == "__main__":
    unittest.main()
