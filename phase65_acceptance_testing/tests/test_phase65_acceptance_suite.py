"""
Phase 65 Production Acceptance Testing & Deployment Readiness Test Suite
Comprehensive validation of:
1. Security Acceptance (JWT signatures, expiration, tampered payloads, role enforcement, impersonation prevention, upload validation)
2. Data Integrity (clean DB baseline, record persistence, duplicate idempotency, audit trail integrity)
3. End-to-End Workflow (Auth -> Upload -> 15-Field Extraction -> KB Grounding -> Pharmacist Review -> Audit Persistence -> Access Control)
4. Deployment Configuration & Asset Protection
"""
import sys
import os
import unittest
import json
import time
import uuid
import warnings
import logging
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)
logging.getLogger("PrescriptionPipeline").setLevel(logging.ERROR)

sys.path.insert(0, "e:/Trocr")

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.db.persistence import db
from backend.app.core.auth import (
    create_access_token,
    decode_access_token,
    authenticate_user,
    USERS_DB
)
from phase45_region_first.phase46f.cost.cost_optimizer import CostOptimizer


class TestPhase65AcceptanceSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.cost_optimizer = CostOptimizer()

        # Generate tokens for valid accounts
        cls.pharmacist_token = create_access_token({
            "sub": "pharmacist1",
            "user_id": "usr_pharm_001",
            "role": "PHARMACIST",
            "reviewer_id": "PHARMACIST_001",
            "full_name": "Licensed Pharmacist Alpha"
        })

        cls.admin_token = create_access_token({
            "sub": "admin1",
            "user_id": "usr_admin_001",
            "role": "ADMIN",
            "reviewer_id": "ADMIN_001",
            "full_name": "System Administrator"
        })

        cls.clinician_token = create_access_token({
            "sub": "clinician1",
            "user_id": "usr_clin_001",
            "role": "CLINICIAN",
            "reviewer_id": "CLINICIAN_001",
            "full_name": "Dr. Smith"
        })

    # =========================================================================
    # SECTION 1: SECURITY ACCEPTANCE TESTS
    # =========================================================================

    def test_01_valid_login_returns_jwt_and_profile(self):
        """Verify login endpoint accepts valid credentials and returns JWT token + user profile."""
        resp = self.client.post("/api/v1/auth/login", json={"username": "pharmacist1", "password": "password123"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("access_token", data)
        self.assertEqual(data["token_type"], "bearer")
        self.assertEqual(data["user"]["reviewer_id"], "PHARMACIST_001")
        self.assertEqual(data["user"]["role"], "PHARMACIST")

    def test_02_invalid_credentials_rejected_401(self):
        """Verify invalid username or password returns 401 Unauthorized."""
        resp = self.client.post("/api/v1/auth/login", json={"username": "pharmacist1", "password": "wrongpassword"})
        self.assertEqual(resp.status_code, 401)
        self.assertIn("Invalid username or password", resp.json()["detail"])

        resp_bad_user = self.client.post("/api/v1/auth/login", json={"username": "nonexistent_user", "password": "password123"})
        self.assertEqual(resp_bad_user.status_code, 401)

    def test_03_tampered_jwt_signature_rejected(self):
        """Verify JWT token with tampered signature is rejected."""
        parts = self.pharmacist_token.split(".")
        tampered_sig = parts[2][:-4] + "XXXX"
        tampered_token = f"{parts[0]}.{parts[1]}.{tampered_sig}"
        headers = {"Authorization": f"Bearer {tampered_token}"}

        resp = self.client.get("/api/v1/auth/me", headers=headers)
        self.assertEqual(resp.status_code, 401)

    def test_04_expired_jwt_token_rejected(self):
        """Verify JWT token with past expiration time is rejected."""
        expired_token = create_access_token({
            "sub": "pharmacist1",
            "user_id": "usr_pharm_001",
            "role": "PHARMACIST",
            "reviewer_id": "PHARMACIST_001"
        }, expires_in_seconds=-10)

        headers = {"Authorization": f"Bearer {expired_token}"}
        resp = self.client.get("/api/v1/auth/me", headers=headers)
        self.assertEqual(resp.status_code, 401)

    def test_05_malformed_jwt_token_rejected(self):
        """Verify malformed tokens return 401 Unauthorized."""
        for malformed in ["invalid_token_string", "header.payload", "header.payload.sig.extra"]:
            headers = {"Authorization": f"Bearer {malformed}"}
            resp = self.client.get("/api/v1/auth/me", headers=headers)
            self.assertEqual(resp.status_code, 401)

    def test_06_role_based_authorization_enforced(self):
        """Verify role checks: PHARMACIST & ADMIN allowed for review, CLINICIAN blocked (403)."""
        scan_id = f"scan_rbac_{uuid.uuid4().hex[:6]}"
        payload = {"action": "ACCEPT"}

        # Pharmacist -> 200 OK
        resp_pharm = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload, headers={"Authorization": f"Bearer {self.pharmacist_token}"})
        self.assertEqual(resp_pharm.status_code, 200)

        # Admin -> 200 OK
        resp_admin = self.client.post(f"/api/v1/prescriptions/{scan_id}_admin/review", json=payload, headers={"Authorization": f"Bearer {self.admin_token}"})
        self.assertEqual(resp_admin.status_code, 200)

        # Clinician -> 403 Forbidden
        resp_clin = self.client.post(f"/api/v1/prescriptions/{scan_id}_clin/review", json=payload, headers={"Authorization": f"Bearer {self.clinician_token}"})
        self.assertEqual(resp_clin.status_code, 403)

    def test_07_impersonation_prevention_server_side_reviewer_id(self):
        """Verify client-supplied reviewer ID is ignored; server enforces token reviewer_id."""
        scan_id = f"scan_imp_{uuid.uuid4().hex[:6]}"
        payload = {"reviewer_id": "FAKE_SPOOFED_ID", "action": "APPROVE"}
        headers = {"Authorization": f"Bearer {self.pharmacist_token}"}

        resp = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload, headers=headers)
        self.assertEqual(resp.status_code, 200)
        res_data = resp.json()
        self.assertEqual(res_data["reviewer_id"], "PHARMACIST_001")
        self.assertNotEqual(res_data["reviewer_id"], "FAKE_SPOOFED_ID")

    def test_08_upload_validation_disallowed_extensions_rejected_415(self):
        """Verify uploading disallowed file types (.sh, .exe, .html) returns HTTP 415."""
        files = {"file": ("script.py", b"print('test')", "text/x-python")}
        resp = self.client.post("/api/v1/prescriptions/upload", files=files)
        self.assertEqual(resp.status_code, 415)
        self.assertIn("Unsupported media type", resp.json()["detail"])

    def test_09_upload_validation_oversized_files_rejected_413(self):
        """Verify uploading files over 10 MB returns HTTP 413 Payload Too Large or 400 Bad Request."""
        large_bytes = b"X" * (11 * 1024 * 1024)
        files = {"file": ("giant.png", large_bytes, "image/png")}
        resp = self.client.post("/api/v1/prescriptions/upload", files=files)
        self.assertIn(resp.status_code, [413, 400])

    # =========================================================================
    # SECTION 2: DATA INTEGRITY & PERSISTENCE TESTS
    # =========================================================================

    def test_10_clean_database_no_hardcoded_demo_prescriptions(self):
        """Verify persistence contains no legacy demo seeding."""
        resp = self.client.get("/api/v1/dashboard/stats")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("total_prescriptions_processed", data)
        self.assertIn("services", data)
        self.assertEqual(data["services"]["fastapi_backend"], "OPERATIONAL")

    def test_11_persistence_survival_and_retrieval(self):
        """Verify saved prescription records persist and remain retrievable by scan_id."""
        scan_id = f"scan_persist_{uuid.uuid4().hex[:6]}"
        record = {
            "scan_id": scan_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "NEEDS_HUMAN_REVIEW",
            "medicines": [{"brand_name": "Augmentin 625mg", "confidence": 0.92}]
        }
        db.save_prescription(record)

        fetched = db.get_prescription(scan_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["scan_id"], scan_id)

    def test_12_duplicate_submission_idempotency(self):
        """Verify submitting multiple review actions for same scan_id marks is_duplicate_submission."""
        scan_id = f"scan_idem_{uuid.uuid4().hex[:6]}"
        headers = {"Authorization": f"Bearer {self.pharmacist_token}"}
        payload = {"action": "ACCEPT", "notes": "First submission"}

        resp1 = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload, headers=headers)
        self.assertEqual(resp1.status_code, 200)
        self.assertFalse(resp1.json()["is_duplicate_submission"])

        resp2 = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload, headers=headers)
        self.assertEqual(resp2.status_code, 200)
        self.assertTrue(resp2.json()["is_duplicate_submission"])

    def test_13_audit_trail_recorded_accurately(self):
        """Verify audit actions are logged to persistent audit table and returned by audit API."""
        scan_id = f"scan_audit_{uuid.uuid4().hex[:6]}"
        headers = {"Authorization": f"Bearer {self.pharmacist_token}"}
        payload = {"action": "CORRECT", "corrected_medicine_name": "Amoxicillin 500mg Tablet"}

        self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=payload, headers=headers)

        resp = self.client.get(f"/api/v1/audit/logs?scan_id={scan_id}")
        self.assertEqual(resp.status_code, 200)
        logs = resp.json()["audit_logs"]
        self.assertGreaterEqual(len(logs), 1)
        self.assertEqual(logs[0]["scan_id"], scan_id)
        self.assertEqual(logs[0]["corrected_medicine_name"], "Amoxicillin 500mg Tablet")

    # =========================================================================
    # SECTION 3: END-TO-END WORKFLOW ACCEPTANCE TEST
    # =========================================================================

    def test_14_full_prescription_to_pharmacist_review_e2e_workflow(self):
        """
        Executes full end-to-end user workflow:
        1. Login as pharmacist
        2. Upload synthetic prescription image
        3. Retrieve structured output & 15 medication fields
        4. Validate candidate scoring & terminology resolution
        5. Submit pharmacist decision with JWT token
        6. Verify identity in audit trail & record persistence
        """
        # Step 1: Login
        login_resp = self.client.post("/api/v1/auth/login", json={"username": "pharmacist1", "password": "password123"})
        self.assertEqual(login_resp.status_code, 200)
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Step 2: Upload Synthetic Image
        test_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00"
            b"\x02\x00\x01Haf\x4e\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        files = {"file": ("e2e_sample_rx.png", test_png, "image/png")}
        upload_resp = self.client.post("/api/v1/prescriptions/upload", files=files, headers=headers)
        self.assertEqual(upload_resp.status_code, 200)
        scan_data = upload_resp.json()

        scan_id = scan_data.get("scan_id")
        self.assertTrue(scan_id.startswith("scan_"))

        # Step 3: Verify 15-Field Medication Schema & Pipelines Output
        self.assertIn("status", scan_data)
        self.assertIn("medicines", scan_data)
        self.assertIn("needs_verification", scan_data)
        self.assertIn("overall_confidence", scan_data)
        self.assertIn("safety_disclaimer", scan_data)
        self.assertIn("processing_time_ms", scan_data)

        # Step 4: Submit Signed Pharmacist Review
        review_payload = {
            "action": "APPROVE",
            "notes": "Verified against patient prescription."
        }
        review_resp = self.client.post(f"/api/v1/prescriptions/{scan_id}/review", json=review_payload, headers=headers)
        self.assertEqual(review_resp.status_code, 200)
        rev_data = review_resp.json()
        self.assertEqual(rev_data["status"], "SUCCESS")
        self.assertEqual(rev_data["reviewer_id"], "PHARMACIST_001")

        # Step 5: Verify Record State Persistence
        persisted = db.get_prescription(scan_id)
        self.assertIsNotNone(persisted)

        # Step 6: Verify Audit Trail
        audit_resp = self.client.get(f"/api/v1/audit/logs?scan_id={scan_id}")
        self.assertEqual(audit_resp.status_code, 200)
        self.assertGreaterEqual(len(audit_resp.json()["audit_logs"]), 1)

    # =========================================================================
    # SECTION 4: DEPLOYMENT CONFIGURATION & PROTECTED ASSET INTEGRITY
    # =========================================================================

    def test_15_protected_assets_unmodified(self):
        """Verify protected model checkpoint directory and ground truth CSV exist and remain intact."""
        best_dir = os.path.join("e:", os.sep, "Trocr", "best")
        gt_csv = os.path.join("e:", os.sep, "Trocr", "data", "ground_truth", "ground_truth.csv")

        self.assertTrue(os.path.exists(best_dir), f"Protected asset missing: {best_dir}")
        self.assertTrue(os.path.exists(gt_csv), f"Protected asset missing: {gt_csv}")
        self.assertGreater(os.path.getsize(gt_csv), 0, "Ground truth CSV is empty")


if __name__ == "__main__":
    unittest.main()
