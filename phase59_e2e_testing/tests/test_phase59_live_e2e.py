"""
Phase 59: Live End-to-End Acceptance & Safety Validation Test Suite
Executes end-to-end integration tests across the FastAPI backend, dual OCR pipeline,
Gemini analyzer, 253k medicine catalog, JSON persistent store, and pharmacist review gates.
"""
import sys
import os
import unittest
import numpy as np
import cv2
import json
from io import BytesIO
from fastapi.testclient import TestClient

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from backend.app.main import app
from backend.app.db.persistence import PrescriptionDatabase, db
from backend.app.db.sqlite_db import SQLITE_DB_FILE

class TestPhase59LiveE2ESuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        # Ensure seed scan is in clean initial state
        db.save_prescription({
            "scan_id": "scan_augmentin_01",
            "timestamp": "2026-10-09 14:00:00",
            "status": "NEEDS_HUMAN_REVIEW",
            "processing_time_ms": 34120,
            "overall_confidence": 0.65,
            "image_filename": "prescription_01.jpg",
            "image_reference": "test_images/prescription_01.jpg",
            "clinic_name": "Apollo Care Clinic, Bengaluru",
            "patient_info": {"raw": "Rajesh Sharma, Male, 50 Yrs"},
            "safety_disclaimer": "AI/OCR confidence indicates extraction confidence, not medical correctness.",
            "medicines": [],
            "needs_verification": [
                {
                    "medicine_name": "Tab Augmentin 625mg",
                    "brand_match": "Augmentin 625mg Tablet",
                    "generic_name": "Amoxicillin and Clavulanate Potassium",
                    "formulation": "Tablet",
                    "strength": "625mg",
                    "confidence_score": 0.92,
                    "status": "NEEDS_HUMAN_REVIEW",
                    "decision_reason": "UNSUPPORTED_INSTRUCTION_GENERATED: Gemini added '1-0-1 after food' not in raw OCR",
                    "raw_ocr_text": "Tab Augmentin 625mg"
                }
            ],
            "medications": [],
            "unparsed_regions": []
        })

        # Create a synthetic prescription image for real upload testing
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Rx: Tab Augmentin 625mg 1-0-1", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(img, "Apollo Clinic - Dr. Sharma", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 0), 2)
        _, img_encoded = cv2.imencode(".jpg", img)
        cls.test_img_bytes = img_encoded.tobytes()

    def test_01_backend_health_and_subsystem_matrix(self):
        # Health check
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

        # Detailed health readiness matrix
        sys_res = self.client.get("/api/v1/system/health")
        self.assertEqual(sys_res.status_code, 200)
        matrix = sys_res.json()
        self.assertEqual(matrix["status"], "OPERATIONAL")
        self.assertIn("trocr_vision_checkpoint", matrix["components"])
        self.assertIn("paddle_ocr_engine", matrix["components"])
        self.assertIn("gemini_context_ai", matrix["components"])

    def test_02_real_prescription_upload_execution(self):
        # Real multipart file upload
        files = {"file": ("e2e_prescription.jpg", self.test_img_bytes, "image/jpeg")}
        res = self.client.post("/api/v1/prescriptions/scan", files=files)
        self.assertEqual(res.status_code, 200)
        
        rec = res.json()
        self.assertIn("scan_id", rec)
        scan_id = rec["scan_id"]
        
        # Verify status and evidence separation
        self.assertIn(rec["status"], ["NEEDS_HUMAN_REVIEW", "SUCCESS"])
        self.assertIn("safety_disclaimer", rec)
        
        # Check detail endpoint
        detail = self.client.get(f"/api/v1/prescriptions/{scan_id}").json()
        self.assertEqual(detail["scan_id"], scan_id)

    def test_03_persistence_reload_and_atomic_store(self):
        # Read directly from DB file using new database instance to verify persistence after restart
        db_instance = PrescriptionDatabase(db_path=SQLITE_DB_FILE)
        prescriptions = db_instance.list_prescriptions()
        self.assertGreaterEqual(len(prescriptions), 1)
        self.assertTrue(os.path.exists(SQLITE_DB_FILE), "SQLite database file should exist")

    def test_04_safety_gate_grounding_and_unverified_instructions(self):
        # Test scan with Gemini unsupported instruction flag
        rec = self.client.get("/api/v1/prescriptions/scan_augmentin_01").json()
        self.assertEqual(rec["status"], "NEEDS_HUMAN_REVIEW")
        
        med = rec["needs_verification"][0]
        self.assertIn("UNSUPPORTED_INSTRUCTION_GENERATED", med["decision_reason"])
        self.assertEqual(med["raw_ocr_text"], "Tab Augmentin 625mg")

    def test_05_reviewer_authorization_and_action_validation(self):
        # Unauthorized reviewer
        unauth = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={"reviewer_id": "ANONYMOUS", "action": "ACCEPT"}
        )
        self.assertEqual(unauth.status_code, 401)
        self.assertIn("Unauthorized", unauth.json()["detail"])

        # Invalid action payload
        invalid_action = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={"reviewer_id": "PHARMACIST_001", "action": "INVALID_ACTION"}
        )
        self.assertEqual(invalid_action.status_code, 400)

        # Authorized valid correction
        valid_review = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={
                "reviewer_id": "PHARMACIST_001",
                "action": "CORRECT",
                "corrected_medicine_name": "Augmentin 625mg Tablet",
                "corrected_strength": "625mg",
                "notes": "Verified dose with prescriber"
            }
        )
        self.assertEqual(valid_review.status_code, 200)
        self.assertEqual(valid_review.json()["status"], "SUCCESS")

        # Verify state transition in persistence
        updated_rec = self.client.get("/api/v1/prescriptions/scan_augmentin_01").json()
        self.assertEqual(updated_rec["status"], "VERIFIED_BY_PHARMACIST")

    def test_06_253k_medicine_retrieval_and_pricing_disclosures(self):
        # Search catalog
        search_res = self.client.get("/api/v1/medicines/search?q=augmentin").json()
        self.assertGreaterEqual(search_res["results_count"], 1)

        # Pharmacy comparison disclosures
        prices = self.client.get("/api/v1/pharmacies/prices?medicine_name=Augmentin").json()
        self.assertEqual(prices["price_comparison_status"], "PRICE_COMPARISON_UNAVAILABLE")
        self.assertEqual(prices["live_inventory_status"], "LIVE_DATA_UNAVAILABLE")

    def test_07_audit_log_provenance(self):
        audit_res = self.client.get("/api/v1/audit/logs").json()
        self.assertGreaterEqual(audit_res["count"], 1)
        log = audit_res["audit_logs"][-1]
        self.assertEqual(log["scan_id"], "scan_augmentin_01")
        self.assertEqual(log["reviewer_id"], "PHARMACIST_001")

if __name__ == "__main__":
    unittest.main()
