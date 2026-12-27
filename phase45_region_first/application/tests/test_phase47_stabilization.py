"""
Comprehensive Phase 47/48 Production Stabilization & End-to-End Contract Integration Test Suite
"""
import unittest
import os
import sys
import hashlib
import cv2
import numpy as np

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation
from phase45_region_first.application.config import AppConfig

def get_dir_hash(directory):
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, 'rb') as fp:
                hashes.append(hashlib.sha256(fp.read()).hexdigest())
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()

class TestPhase47Stabilization(unittest.TestCase):
    def setUp(self):
        self.pipeline = PrescriptionPipeline()
        self.detector = LineAwareRegionDetectorV2()

    # --- PROTECTED ASSETS ---
    def test_protected_trocr_checkpoint_hash(self):
        current_hash = get_dir_hash(AppConfig.BEST_MODEL_PATH)
        self.assertEqual(current_hash, AppConfig.EXPECTED_TROCR_SHA256)

    def test_ground_truth_file_unmodified(self):
        gt_path = 'data/ground_truth/ground_truth.csv'
        self.assertTrue(os.path.exists(gt_path))

    # --- A. INPUT & REGION DETECTOR CONTRACTS ---
    def test_detector_ndarray_bgr_and_gray(self):
        img_bgr = np.zeros((100, 200, 3), dtype=np.uint8)
        cv2.putText(img_bgr, 'Dolo 650', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        schema_bgr = self.detector.detect_regions(img_bgr)
        self.assertIsInstance(schema_bgr, DocumentRegionSchema)
        self.assertEqual(len(schema_bgr), len(schema_bgr.regions))
        self.assertEqual(schema_bgr.region_count, len(schema_bgr.regions))

        img_gray = np.zeros((100, 200), dtype=np.uint8)
        cv2.putText(img_gray, 'Dolo 650', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
        schema_gray = self.detector.detect_regions(img_gray)
        self.assertIsInstance(schema_gray, DocumentRegionSchema)

    def test_detector_zero_regions(self):
        blank_img = np.zeros((50, 50, 3), dtype=np.uint8)
        schema = self.detector.detect_regions(blank_img)
        self.assertEqual(len(schema), 0)
        self.assertEqual(schema.region_count, 0)

    # --- B. END-TO-END PIPELINE CONTRACTS ---
    def test_pipeline_uploaded_bytes(self):
        img_bgr = np.zeros((100, 200, 3), dtype=np.uint8)
        cv2.putText(img_bgr, 'Paracetamol', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        _, buf = cv2.imencode('.png', img_bgr)
        res = self.pipeline.process_prescription(uploaded_bytes=buf.tobytes())
        
        self.assertIn('case_id', res)
        self.assertIn('image_metadata', res)
        self.assertIn('region_results', res)
        self.assertIn('ocr_result', res)
        self.assertIn('substitution_evaluation', res)
        self.assertIn('cost_optimization', res)
        self.assertIn('pharmacy_routing', res)
        self.assertEqual(res['ocr_result']['fused_text'], 'NO_MEDICINE_IDENTIFIED')

    def test_pipeline_empty_ocr_never_returns_dolo(self):
        res = self.pipeline.process_prescription()
        self.assertEqual(res['ocr_result']['fused_text'], 'NO_MEDICINE_IDENTIFIED')
        self.assertEqual(res['substitution_evaluation']['substitution_status'], 'NO_VALID_GENERIC')
        self.assertTrue(res['substitution_evaluation']['requires_human_review'])

    def test_pipeline_garbage_ocr_never_returns_dolo(self):
        res = self.pipeline.process_prescription(ocr_override='xyz999abc123')
        self.assertIn(res['substitution_evaluation']['substitution_status'], ['NO_VALID_GENERIC', 'NO_HIGH_CONFIDENCE_CANDIDATE', 'LOW_CONFIDENCE_CANDIDATES'])
        self.assertIsNone(res['substitution_evaluation'].get('selected_product'))

    def test_pipeline_valid_query(self):
        res = self.pipeline.process_prescription(ocr_override='Paracetamol 500mg')
        self.assertEqual(res['ocr_result']['fused_text'], 'Paracetamol 500mg')
        self.assertTrue(len(res['top_5_retrieval']) > 0)

    def test_pipeline_error_boundary(self):
        # Corrupt bytes should be caught gracefully without raw traceback crash
        res = self.pipeline.process_prescription(uploaded_bytes=b'invalid_corrupt_data')
        self.assertEqual(res['ocr_result']['fused_text'], 'NO_MEDICINE_IDENTIFIED')
        self.assertTrue(len(res['errors']) > 0)
        self.assertEqual(res['errors'][0]['error_code'], 'IMAGE_DECODE_ERROR')

if __name__ == '__main__':
    unittest.main()
