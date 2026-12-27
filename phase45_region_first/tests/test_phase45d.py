"""
Phase 45 Unit Tests for Line-Aware Detector V2 and ResNet Classifier Integration
"""
import unittest
import os
import cv2
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2
from phase45_region_first.region_detection.resnet_classifier_adapter import ResNetTextTypeClassifier

class TestPhase45D(unittest.TestCase):
    def test_protected_best_model_integrity(self):
        self.assertTrue(os.path.exists("e:/Trocr/best"))

    def test_detector_v2_tight_boxes(self):
        v2 = LineAwareRegionDetectorV2()
        test_img = "data/indian_domain/clean/IND_0099.jpg"
        self.assertTrue(os.path.exists(test_img))
        
        schema = v2.detect_regions(test_img, doc_id="TEST_0099")
        self.assertGreater(len(schema.regions), 20)
        
        # Verify no single box exceeds 35% total area ratio
        img = cv2.imread(test_img)
        h, w, _ = img.shape
        total_area = h * w
        
        for reg in schema.regions:
            x1, y1, x2, y2 = reg.bbox
            box_area = (x2 - x1) * (y2 - y1)
            self.assertLessEqual(box_area / total_area, 0.35)

    def test_resnet_classifier_loading(self):
        clf = ResNetTextTypeClassifier()
        loaded = clf.load()
        self.assertTrue(loaded)
        self.assertEqual(clf.status, "READY")

if __name__ == "__main__":
    unittest.main()
