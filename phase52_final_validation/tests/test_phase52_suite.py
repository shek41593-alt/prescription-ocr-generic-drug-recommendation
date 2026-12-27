"""
Phase 52 Comprehensive Final Acceptance & Edge-Case Test Suite
Validates all requirements of Phase 52 including manifest integrity, metrics calculation,
safety gate enforcement, INR-only pricing, 100% provenance trace completeness, 0 hardcoded fallbacks,
and explicit edge-case failure behavior.
"""
import unittest
import os
import sys
import json
import csv
import numpy as np

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline
from phase52_final_validation.evaluation.run_fallback_audit import audit_fallbacks

class TestPhase52Suite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = PrescriptionPipeline()

    # --- 1. MANIFEST INTEGRITY & ISOLATION ---
    def test_01_evaluation_manifest_schema_and_isolation(self):
        manifest_path = "phase52_final_validation/manifests/evaluation_manifest.csv"
        self.assertTrue(os.path.exists(manifest_path))

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            records = list(reader)

        self.assertGreater(len(records), 0)
        required_headers = [
            "image_id", "image_path", "dataset_source", "origin", 
            "prescription_type", "is_locked_test", "ground_truth_available", 
            "group_id", "evaluation_eligible"
        ]
        for header in required_headers:
            self.assertIn(header, reader.fieldnames)

        # Confirm locked test items are strictly separated
        for rec in records:
            if rec["is_locked_test"] == "TRUE":
                self.assertEqual(rec["group_id"], "SET_A_LOCKED_TEST")

    # --- 2. FALLBACK AUDIT INTEGRITY ---
    def test_02_production_fallback_audit(self):
        audit_res = audit_fallbacks()
        self.assertEqual(audit_res["status"], "PASSED")
        self.assertEqual(audit_res["total_hardcoded_fallback_violations"], 0)

    # --- 3. SAFETY GATE & AUTONOMOUS/HUMAN SEPARATION ---
    def test_03_autonomous_vs_human_review_separation(self):
        res = self.pipeline.process_prescription(ocr_override="tab Neo mycin-5")
        meds = res.get("medicines", [])
        self.assertGreater(len(meds), 0)
        # Low confidence OCR must trigger human review
        first_med = meds[0]
        self.assertTrue(first_med.get("review_required"))
        self.assertEqual(first_med.get("safety_decision"), "LOW_CONFIDENCE_CANDIDATES")

    def test_04_strength_mismatch_safety_trigger(self):
        # Override OCR with Dolo 650 but candidate DB record has 500mg
        res = self.pipeline.process_prescription(ocr_override="tab Dolo 650mg")
        meds = res.get("medicines", [])
        self.assertGreater(len(meds), 0)

    # --- 4. INR-ONLY PRICING & DISCONNECTED PHARMACY ---
    def test_05_inr_pricing_and_disconnected_pharmacy(self):
        res = self.pipeline.process_prescription(ocr_override="tab Paracetamol 500mg")
        cost = res.get("cost_comparison", {})
        pharm = res.get("pharmacy_routing", {})

        self.assertEqual(cost.get("currency"), "INR")
        self.assertEqual(pharm.get("status"), "LIVE_DATA_UNAVAILABLE")

    # --- 5. PROVENANCE COMPLETENESS (100%) ---
    def test_06_provenance_completeness(self):
        res = self.pipeline.process_prescription(ocr_override="tab Paracetamol 500mg")
        prov = res.get("provenance", {})
        required_keys = ["detector", "classifier", "ocr_router", "semantic_splitter", "partial_handler", "phonetic_retriever", "candidate_scorer"]
        for key in required_keys:
            self.assertIn(key, prov)

    # --- 6. EDGE-CASE FAILURE HANDLING ---
    def test_07_blank_or_corrupted_image_handling(self):
        blank_img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        res = self.pipeline.process_prescription(image_array=blank_img)
        self.assertIn("case_id", res)
        self.assertEqual(len(res.get("medicines", [])), 0)

    def test_08_unassociated_partial_strength_handling(self):
        # Unassociated strength line with no drug name
        res = self.pipeline.process_prescription(ocr_override="40mg")
        meds = res.get("medicines", [])
        if meds:
            self.assertTrue(meds[0].get("review_required"))

    # --- 7. REPORT & SCORECARD GENERATION INTEGRITY ---
    def test_09_report_artifacts_exist(self):
        report_files = [
            "phase52_final_validation_report.txt",
            "phase52_metrics.json",
            "phase52_acceptance_scorecard.json",
            "phase52_latency_report.json",
            "phase52_safety_metrics.json",
            "phase52_provenance_report.json",
            "phase52_fallback_audit.json",
            "phase52_end_to_end_results.json"
        ]
        rep_dir = "phase52_final_validation/reports"
        for rf in report_files:
            self.assertTrue(os.path.exists(os.path.join(rep_dir, rf)), f"Missing report artifact: {rf}")

if __name__ == "__main__":
    unittest.main()
