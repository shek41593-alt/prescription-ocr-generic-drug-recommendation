"""
Phase 47 Application Configuration Module
"""
import os

class AppConfig:
    PROJECT_ROOT = r"E:\Trocr"
    BEST_MODEL_PATH = os.path.join(PROJECT_ROOT, "best")
    KB_V3_PATH = os.path.join(PROJECT_ROOT, "phase45_region_first", "phase46e", "data", "manifests", "evidence_enriched_medicine_kb_v3.csv")
    GROUND_TRUTH_PATH = os.path.join(PROJECT_ROOT, "data", "ground_truth", "ground_truth.csv")
    EXPECTED_TROCR_SHA256 = "1230826b3b2243664a1f4d50ddd1bcef7b05545e9a92d6414a8ed941993cbfe9"
    TEMP_DIR = os.path.join(PROJECT_ROOT, "phase45_region_first", "application", "demo")
