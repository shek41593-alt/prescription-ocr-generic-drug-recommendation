"""
FastAPI Backend Integration & Android Endpoint Contract Verification Suite
"""
import sys
import unittest
import io
import json
from fastapi.testclient import TestClient

sys.path.insert(0, "e:/Trocr")
from backend.app.main import app

class TestPrescriptionsAPIContract(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_01_health_and_root(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_02_prescriptions_scan_upload(self):
        # Create a simple 10x10 synthetic image in memory
        import cv2
        import numpy as np
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode('.jpg', img)
        img_bytes = img_encoded.tobytes()

        response = self.client.post(
            "/api/v1/prescriptions/scan",
            files={"file": ("test_prescription.jpg", img_bytes, "image/jpeg")}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        # Verify Android DTO Schema Parity
        self.assertIn("status", data)
        self.assertIn("scan_id", data)
        self.assertIn("processing_time_ms", data)
        self.assertIn("medications", data)
        self.assertIn("needs_verification", data)
        self.assertIn("safety_disclaimer", data)

    def test_03_scan_status_query(self):
        res = self.client.get("/api/v1/prescriptions/scan_test123/status")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["scan_id"], "scan_test123")
        self.assertEqual(data["status"], "COMPLETED")

    def test_04_human_review_submission(self):
        review_payload = {
            "reviewer_id": "PHARMACIST_007",
            "action": "CORRECT",
            "corrected_medicine_name": "Neomycin 500mg",
            "corrected_strength": "500mg",
            "corrected_dosage_form": "Tab",
            "rejection_reason": None
        }

        res = self.client.post(
            "/api/v1/prescriptions/scan_test123/review",
            json=review_payload
        )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["audit_record"]["reviewer_id"], "PHARMACIST_007")

    def test_05_invalid_input_error_handling(self):
        # Requesting status for nonexistent endpoint or posting invalid payload
        res = self.client.post("/api/v1/prescriptions/scan", data={})
        self.assertEqual(res.status_code, 422)

if __name__ == "__main__":
    unittest.main()
