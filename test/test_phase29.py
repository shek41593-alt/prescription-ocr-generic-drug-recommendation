import os
import sys
import json
import pandas as pd

BASE_DIR = r"E:\Trocr"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.metric_engine import compute_detailed_metrics
from scripts.phase29_normalization_audit import audit_normalization_levels
from scripts.phase29_forensics import execute_phase29_forensics

RESULTS_DIR = os.path.join(BASE_DIR, "results", "phase29")
os.makedirs(RESULTS_DIR, exist_ok=True)

P28_GT_PATH = os.path.join(BASE_DIR, "results", "phase28", "phase28_ground_truth_comparison.csv")

def run_phase29_evaluation():
    print("=" * 60)
    print("PHASE 29 — GROUND-TRUTH FORENSICS EVALUATION")
    print("=" * 60)

    # 1. Unit Tests
    norm_res = audit_normalization_levels("1 gm", "1 g")
    assert norm_res["normalized_match"], "Normalization audit failed"

    metrics_test = compute_detailed_metrics(pd.DataFrame([{
        "gt_type": "MEDICATION", "is_full_line_match": True, "medicine_match": True, "generic_match": True, "strength_match": True, "route_match": True, "frequency_match": True
    }]))
    assert metrics_test["full_line_v1_accuracy"] == 100.0, "Metric engine failed"
    print("✅ Metric Engine & Normalization Audit Unit Tests Passed.")

    # 2. Execute Forensics Pipeline
    execute_phase29_forensics()

    print("✅ Phase 29 Evaluation Completed Successfully.")

if __name__ == "__main__":
    run_phase29_evaluation()
