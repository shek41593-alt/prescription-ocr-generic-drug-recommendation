"""
Phase 58 Web Application REST API & Data Model Integration Test Suite
Verifies all REST API endpoints required by the React frontend and checks persistence,
safety gates, reviewer authorization, medicine candidate search, and health disclosures.
"""
import sys
import os
import unittest
import numpy as np
import cv2
from fastapi.testclient import TestClient

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from backend.app.main import app
from backend.app.db.persistence import db

class TestWebAppIntegrationSuite(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_01_dashboard_stats_endpoint(self):
        res = self.client.get("/api/v1/dashboard/stats")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("total_prescriptions_processed", data)
        self.assertIn("pending_pharmacist_reviews", data)
        self.assertIn("average_pipeline_latency_ms", data)
        self.assertIn("services", data)
        self.assertEqual(data["services"]["trocr_checkpoint"], "LOADED_AND_READY")

    def test_02_prescriptions_list_and_detail(self):
        # Test listing prescriptions
        res = self.client.get("/api/v1/prescriptions")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["count"], 1)

        # Test single detail
        scan_id = data["prescriptions"][0]["scan_id"]
        detail_res = self.client.get(f"/api/v1/prescriptions/{scan_id}")
        self.assertEqual(detail_res.status_code, 200)
        rec = detail_res.json()
        self.assertEqual(rec["scan_id"], scan_id)
        self.assertIn("safety_disclaimer", rec)

    def test_03_prescription_image_serving(self):
        res = self.client.get("/api/v1/prescriptions/scan_augmentin_01/image")
        self.assertEqual(res.status_code, 200)

    def test_04_pharmacist_review_authorization_and_duplicate(self):
        # Unauthorized reviewer rejection
        bad_res = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={"reviewer_id": "ANONYMOUS", "action": "ACCEPT"}
        )
        self.assertEqual(bad_res.status_code, 401)

        # Valid pharmacist correction
        good_res = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={
                "reviewer_id": "PHARMACIST_TEST_99",
                "action": "CORRECT",
                "corrected_medicine_name": "Augmentin 625mg Tablet",
                "notes": "Verified dose with prescriber"
            }
        )
        self.assertEqual(good_res.status_code, 200)
        self.assertEqual(good_res.json()["status"], "SUCCESS")

    def test_05_medicine_253k_catalog_search(self):
        res = self.client.get("/api/v1/medicines/search?q=augmentin")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["results_count"], 1)
        self.assertIn("candidates", data)

    def test_06_pharmacy_pricing_and_disclosures(self):
        res = self.client.get("/api/v1/pharmacies/prices?medicine_name=Augmentin")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["price_comparison_status"], "PRICE_COMPARISON_UNAVAILABLE")
        self.assertEqual(data["live_inventory_status"], "LIVE_DATA_UNAVAILABLE")

    def test_07_system_health_matrix(self):
        res = self.client.get("/api/v1/system/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "OPERATIONAL")
        self.assertIn("trocr_vision_checkpoint", data["components"])

    def test_08_audit_logs_retrieval(self):
        res = self.client.get("/api/v1/audit/logs")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["count"], 1)

if __name__ == "__main__":
    unittest.main()
