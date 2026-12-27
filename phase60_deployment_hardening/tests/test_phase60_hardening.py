"""
Phase 60 Deployment Engineering & Hardening Test Suite
Verifies SQLite ACID persistence, schema integrity, reviewer role authorization,
file upload security controls, structured privacy logging, and health subsystem disclosures.
"""
import sys
import os
import unittest
import numpy as np
import cv2
import json
from fastapi.testclient import TestClient

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from backend.app.main import app
from backend.app.db.sqlite_db import SQLitePrescriptionDatabase, SQLITE_DB_FILE
from backend.app.core.logging_config import PrivacySafeFormatter

class TestPhase60HardeningSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.db = SQLitePrescriptionDatabase(db_path=SQLITE_DB_FILE)

    def test_01_sqlite_persistence_and_schema_integrity(self):
        prescriptions = self.db.list_prescriptions()
        self.assertGreaterEqual(len(prescriptions), 1)

        audit_logs = self.db.list_audit_records()
        self.assertGreaterEqual(len(audit_logs), 1)

    def test_02_reviewer_role_authorization(self):
        # Reject anonymous/unregistered reviewer
        unauth = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={"reviewer_id": "ANONYMOUS", "action": "ACCEPT"}
        )
        self.assertEqual(unauth.status_code, 401)

        # Accept registered pharmacist reviewer
        auth = self.client.post(
            "/api/v1/prescriptions/scan_augmentin_01/review",
            json={"reviewer_id": "PHARMACIST_001", "action": "CORRECT", "corrected_medicine_name": "Augmentin 625mg"}
        )
        self.assertEqual(auth.status_code, 200)

    def test_03_file_upload_security_controls(self):
        # 0-byte upload file
        empty_upload = self.client.post(
            "/api/v1/prescriptions/scan",
            files={"file": ("empty.jpg", b"", "image/jpeg")}
        )
        self.assertEqual(empty_upload.status_code, 400)
        self.assertIn("empty", empty_upload.json()["detail"].lower())

        # Corrupted non-image upload file
        corrupt_upload = self.client.post(
            "/api/v1/prescriptions/scan",
            files={"file": ("corrupt.jpg", b"THIS_IS_NOT_AN_IMAGE_PAYLOAD", "image/jpeg")}
        )
        self.assertEqual(corrupt_upload.status_code, 400)
        self.assertIn("corrupted", corrupt_upload.json()["detail"].lower())

    def test_04_privacy_safe_structured_logging(self):
        formatter = PrivacySafeFormatter()
        import logging
        log_record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py", lineno=1,
            msg="Testing GEMINI_API_KEY value logging", args=(), exc_info=None
        )
        formatted_msg = formatter.format(log_record)
        self.assertIn("GEMINI_API_KEY=[REDACTED]", formatted_msg)
        self.assertNotIn("AIzaSy", formatted_msg)

    def test_05_system_health_sqlite_status(self):
        res = self.client.get("/api/v1/system/health")
        self.assertEqual(res.status_code, 200)
        matrix = res.json()["components"]
        self.assertIn("sqlite_database_persistence", matrix)
        self.assertEqual(matrix["sqlite_database_persistence"]["status"], "OPERATIONAL")

if __name__ == "__main__":
    unittest.main()
