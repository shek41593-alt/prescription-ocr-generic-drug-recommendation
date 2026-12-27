#!/usr/bin/env python3
"""
Controlled Memory-Safe OCR Baseline Benchmark Runner
Location: evaluation/run_controlled_baseline_benchmark.py

Strict Operational Constraints:
1. Zero attempt to load the 1.33 GB TrOCR checkpoint to protect host memory stability.
2. TrOCR pipelines (TrOCR_LineSegmented, TrOCR_DirectPage_Ablation) are marked BLOCKED,
   not as completed OCR evaluations, and excluded from OCR recognition comparison.
3. Evaluates the three operational configurations against the 17 locked test images:
   - PaddleOCR_FullPage
   - Fusion_Confidence in explicit PaddleOCR-only fallback mode
   - Fusion_LexiconAware in explicit PaddleOCR-only fallback mode
4. Verifies database remains unmodified (recording SHA-256 and mtime before & after).
5. Computes true CER and WER via jiwer 4.0.0.
6. Clearly labels fallback configurations and discloses that they do not represent two-model fusion.
7. Saves outputs to results/safe_baseline_benchmark/run_controlled_YYYYMMDD_HHMMSS/.
"""

import os
import sys
import csv
import json
import time
import re
import hashlib
import gc
import ctypes
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional

# Enforce offline execution to guarantee zero network or external API calls
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PADDLE_OFFLINE"] = "1"
os.environ["TQDM_DISABLE"] = "1"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import jiwer

# Repository Model Adapters and Components (TrOCR strictly omitted)
from phase45_region_first.models.paddleocr.paddle_adapter import PaddleOCRAdapter
from phase45_region_first.fusion.model_fusion import RegionOCRAdapterFusion
from phase53_enhanced_ocr.fusion.lexicon_fusion import LexiconAwareOCRAdapterFusion
from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2

# File path for SQLite database integrity check (zero read/write on DB)
SQLITE_DB_FILE = os.path.join(PROJECT_ROOT, "backend", "data", "persistence", "prescriptions.db")


def get_windows_memory_status() -> Dict[str, float]:
    """Retrieves current host physical and virtual memory in MB using Windows API."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "avail_phys_mb": stat.ullAvailPhys / (1024 * 1024),
            "total_phys_mb": stat.ullTotalPhys / (1024 * 1024),
            "avail_pagefile_mb": stat.ullAvailPageFile / (1024 * 1024),
            "avail_virtual_mb": stat.ullAvailVirtual / (1024 * 1024),
        }
    except Exception:
        return {
            "avail_phys_mb": 9999.0,
            "total_phys_mb": 0.0,
            "avail_pagefile_mb": 0.0,
            "avail_virtual_mb": 0.0,
        }


def compute_sha256(filepath: str) -> str:
    """Calculates SHA-256 hash of a file for integrity verification."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text_for_metrics(text: str) -> str:
    """Standardizes whitespace and strips characters for fair evaluation."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def compute_sample_metrics(reference: str, hypothesis: str) -> Dict[str, Any]:
    """
    Computes true CER and WER using jiwer 4.0.0.
    CER: Character-level Levenshtein edit distance / reference characters.
    WER: Word-level Levenshtein edit distance / reference words.
    """
    ref_norm = normalize_text_for_metrics(reference)
    hyp_norm = normalize_text_for_metrics(hypothesis)

    ref_lower = ref_norm.lower()
    hyp_lower = hyp_norm.lower()

    exact_match = 1 if (hyp_lower == ref_lower and len(ref_lower) > 0) else 0

    if not ref_norm:
        cer = 0.0 if not hyp_norm else 1.0
        wer = 0.0 if not hyp_norm else 1.0
        cer_lower = cer
        wer_lower = wer
    else:
        try:
            cer = float(jiwer.cer(ref_norm, hyp_norm))
        except Exception:
            cer = 1.0

        try:
            cer_lower = float(jiwer.cer(ref_lower, hyp_lower))
        except Exception:
            cer_lower = 1.0

        ref_words = ref_norm.split()
        if not ref_words:
            wer = 0.0 if not hyp_norm.split() else 1.0
            wer_lower = wer
        else:
            try:
                wer = float(jiwer.wer(ref_norm, hyp_norm))
            except Exception:
                wer = 1.0

            try:
                wer_lower = float(jiwer.wer(ref_lower, hyp_lower))
            except Exception:
                wer_lower = 1.0

    return {
        "cer_raw": round(cer, 4),
        "wer_raw": round(wer, 4),
        "cer_lower": round(cer_lower, 4),
        "wer_lower": round(wer_lower, 4),
        "exact_match": exact_match,
        "ref_char_len": len(ref_norm),
        "hyp_char_len": len(hyp_norm),
        "ref_word_len": len(ref_norm.split()),
        "hyp_word_len": len(hyp_norm.split())
    }


class ControlledBaselineBenchmarkRunner:
    def __init__(self, output_base_dir: Optional[str] = None):
        self.project_root = PROJECT_ROOT
        self.locked_manifest_path = os.path.join(
            self.project_root, "phase44a_training_package", "manifests", "test_manifest_locked.csv"
        )
        self.ground_truth_path = os.path.join(
            self.project_root, "data", "ground_truth", "ground_truth.csv"
        )
        self.sqlite_db_file = SQLITE_DB_FILE

        if output_base_dir:
            self.output_base = output_base_dir
        else:
            self.output_base = os.path.join(self.project_root, "results", "safe_baseline_benchmark")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_run_name = f"run_controlled_{timestamp}"
        self.run_dir = os.path.join(self.output_base, base_run_name)
        counter = 1
        while os.path.exists(self.run_dir):
            self.run_dir = os.path.join(self.output_base, f"{base_run_name}_{counter:02d}")
            counter += 1

        self.detector = None
        self.paddle = None
        self.region_fusion = None
        self.lexicon_fusion = None
        self.catalog_matcher = None

        self.db_sha_before = None
        self.db_mtime_before = None

    def audit_database_pre_execution(self):
        """Records DB file hash and mtime to guarantee zero database writes."""
        if os.path.exists(self.sqlite_db_file):
            self.db_sha_before = compute_sha256(self.sqlite_db_file)
            self.db_mtime_before = os.path.getmtime(self.sqlite_db_file)
        else:
            self.db_sha_before = "NOT_FOUND"
            self.db_mtime_before = 0

    def verify_database_unmodified(self) -> Dict[str, Any]:
        """Confirms that the SQLite database was strictly read-only."""
        if not os.path.exists(self.sqlite_db_file):
            return {"status": "NOT_APPLICABLE", "modified": False}

        sha_after = compute_sha256(self.sqlite_db_file)
        mtime_after = os.path.getmtime(self.sqlite_db_file)

        unmodified = (sha_after == self.db_sha_before) and (mtime_after == self.db_mtime_before)
        return {
            "status": "STRICTLY_READ_ONLY" if unmodified else "WARNING_MODIFIED",
            "db_path": self.sqlite_db_file,
            "sha_before": self.db_sha_before,
            "sha_after": sha_after,
            "mtime_before": self.db_mtime_before,
            "mtime_after": mtime_after,
            "unmodified": unmodified
        }

    def prevalidate_test_manifest(self) -> List[Dict[str, Any]]:
        """
        Validates schema, image readability, and transcriptions of test_manifest_locked.csv
        BEFORE running inference.
        """
        if not os.path.exists(self.locked_manifest_path):
            raise FileNotFoundError(f"Locked test manifest missing: {self.locked_manifest_path}")

        records = []
        with open(self.locked_manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required_cols = {"image_path", "image_id", "transcription"}
            missing_cols = required_cols - set(reader.fieldnames or [])
            if missing_cols:
                raise ValueError(f"Manifest missing required columns: {missing_cols}")

            for idx, r in enumerate(reader, 1):
                rel_path = r.get("image_path", "").strip()
                full_path = os.path.join(self.project_root, rel_path)
                image_id = r.get("image_id") or r.get("sample_id") or f"TEST_{idx:03d}"
                gt_text = r.get("transcription", "").strip()
                exists = os.path.exists(full_path)

                is_readable = False
                dims = None
                if exists:
                    try:
                        img = cv2.imread(full_path)
                        if img is not None:
                            is_readable = True
                            dims = img.shape
                            del img
                    except Exception:
                        is_readable = False

                if not gt_text:
                    raise ValueError(f"Sample {image_id} has empty transcription in locked test manifest!")

                if not is_readable:
                    raise IOError(f"Sample {image_id} image at {full_path} cannot be read by cv2.imread!")

                records.append({
                    "sample_index": idx,
                    "image_id": image_id,
                    "rel_path": rel_path,
                    "full_path": full_path,
                    "exists": exists,
                    "is_readable": is_readable,
                    "dimensions": dims,
                    "ground_truth": gt_text,
                    "sha256": compute_sha256(full_path) if exists else "NOT_FOUND"
                })

        gc.collect()
        print(f"[PREVALIDATE] All {len(records)} test records verified (readable images & non-empty ground truth).")
        return records

    def load_safe_models(self) -> Dict[str, str]:
        """
        Loads only memory-safe models (PaddleOCR, RegionDetector, Fusion, Matcher).
        Strictly omits TrOCR checkpoint loading to guarantee host memory safety.
        """
        status = {}

        print("[INIT] Loading LineAwareRegionDetectorV2...")
        self.detector = LineAwareRegionDetectorV2()
        status["LineAwareRegionDetectorV2"] = "READY"

        print("[INIT] Loading PaddleOCRAdapter...")
        self.paddle = PaddleOCRAdapter()
        paddle_ok = self.paddle.load()
        status["PaddleOCRAdapter"] = "READY" if paddle_ok else "BLOCKED"
        print(f"       PaddleOCR status: {self.paddle.status}")

        print("[INIT] Loading Fusion Engines in Fallback Mode (PaddleOCR single-model)...")
        self.region_fusion = RegionOCRAdapterFusion()
        self.lexicon_fusion = LexiconAwareOCRAdapterFusion()
        status["RegionOCRAdapterFusion"] = "READY_FALLBACK_MODE"
        status["LexiconAwareOCRAdapterFusion"] = "READY_FALLBACK_MODE"

        print("[INIT] Database Access Guard: Prescription database access strictly omitted.")
        self.catalog_matcher = None
        status["ClinicalCatalogMatcher"] = "OMITTED_PER_DB_CONSTRAINT"

        print("[INIT] Memory Guard: TrOCR checkpoint loading strictly omitted (marked BLOCKED).")
        status["EnhancedTrOCRAdapter"] = "BLOCKED_HOST_RAM_CONSTRAINT"

        return status

    def run_paddle_full_page(self, img_path: str) -> Dict[str, Any]:
        """Runs PaddleOCR directly on full page image."""
        t0 = time.time()
        try:
            out = self.paddle.predict(img_path)
            lat = round((time.time() - t0) * 1000, 2)
            pred_text = out.get("text", "").strip()
            conf = out.get("confidence", 0.0)
            return {
                "text": pred_text,
                "adapter_reported_confidence": conf,
                "latency_ms": lat,
                "status": "SUCCESS" if pred_text else "EMPTY_PREDICTION",
                "error": None
            }
        except (cv2.error, MemoryError, Exception) as e:
            lat = round((time.time() - t0) * 1000, 2)
            return {
                "text": "",
                "adapter_reported_confidence": 0.0,
                "latency_ms": lat,
                "status": "ERROR",
                "error": str(e)
            }

    def run_line_fallback_fusions(
        self, img: np.ndarray, doc_id: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Extracts line candidate crops once and passes to both fusion engines.
        Minimizes latency and prevents OpenCV/Paddle memory fragmentation.
        """
        t0 = time.time()
        try:
            if img is None:
                raise ValueError(f"run_line_fallback_fusions received None image for doc_id {doc_id}")

            doc_schema = self.detector.detect_regions(img, doc_id=doc_id)
            regions = doc_schema.regions

            # Simulated TrOCR blocked output conforming to contract
            t_blocked = {
                "model": "EnhancedTrOCR",
                "model_name": "EnhancedTrOCR",
                "status": "BLOCKED",
                "text": "",
                "confidence": 0.0
            }

            conf_lines = []
            conf_agrs = []
            lex_lines = []
            lex_agrs = []

            for reg in regions:
                x1, y1, x2, y2 = reg.bbox
                crop = img[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 10:
                    del crop
                    continue

                p_out = self.paddle.predict(crop)
                p_out["model_name"] = "PaddleOCR"
                if "model" not in p_out:
                    p_out["model"] = "PaddleOCR"

                # Run Confidence Fusion Fallback
                f_conf_res = self.region_fusion.fuse_predictions([t_blocked, p_out])
                c_cand = f_conf_res.get("candidate", "").strip()
                if c_cand:
                    conf_lines.append(c_cand)
                    conf_agrs.append(f_conf_res.get("agreement_score", 0.8))

                # Run Lexicon Fusion Fallback
                f_lex_res = self.lexicon_fusion.fuse_predictions([t_blocked, p_out])
                l_cand = f_lex_res.get("candidate", "").strip()
                if l_cand:
                    lex_lines.append(l_cand)
                    lex_agrs.append(f_lex_res.get("agreement_score", 0.8))

                del crop

            del regions
            del doc_schema

            lat = round((time.time() - t0) * 1000, 2)
            c_text = "\n".join(conf_lines)
            l_text = "\n".join(lex_lines)
            c_avg = float(sum(conf_agrs) / len(conf_agrs)) if conf_agrs else 0.0
            l_avg = float(sum(lex_agrs) / len(lex_agrs)) if lex_agrs else 0.0

            res_conf = {
                "text": c_text,
                "adapter_reported_confidence": c_avg,
                "latency_ms": lat,
                "line_count": len(conf_lines),
                "status": "SUCCESS" if c_text else "EMPTY_PREDICTION",
                "error": None
            }
            res_lex = {
                "text": l_text,
                "adapter_reported_confidence": l_avg,
                "latency_ms": lat,
                "line_count": len(lex_lines),
                "status": "SUCCESS" if l_text else "EMPTY_PREDICTION",
                "error": None
            }
            return res_conf, res_lex
        except (cv2.error, MemoryError, Exception) as e:
            lat = round((time.time() - t0) * 1000, 2)
            err_dict = {
                "text": "",
                "adapter_reported_confidence": 0.0,
                "latency_ms": lat,
                "line_count": 0,
                "status": "ERROR",
                "error": str(e)
            }
            return err_dict, err_dict

    def evaluate_catalogue_retrieval(
        self, sample_predictions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        EXPLORATORY PHARMACY CATALOGUE LEXICAL RETRIEVAL BENCHMARK.
        Strictly omitted per project benchmark constraints (zero read/write on prescription database).
        """
        print("[EVAL] Catalogue retrieval evaluation strictly omitted (database access zero-tolerance policy).")
        return {
            "evaluation_type": "Exploratory Pharmacy Catalogue Lexical Retrieval (Omitted per constraint)",
            "disclaimer": (
                "Prescription database catalogue retrieval was strictly omitted per benchmark constraints "
                "(zero read or write operations against the prescription database)."
            ),
            "similarity_threshold": 80.0,
            "models": {}
        }

    def execute_controlled_benchmark(self) -> Dict[str, Any]:
        """
        Executes controlled, memory-safe benchmark on the 17 locked test images.
        Evaluates PaddleOCR and both fallback fusion configurations.
        """
        records = self.prevalidate_test_manifest()
        self.audit_database_pre_execution()

        os.makedirs(self.run_dir, exist_ok=False)
        print(f"\n{'='*75}\nCONTROLLED OCR BASELINE BENCHMARK EXECUTION\nRun Directory: {self.run_dir}\n{'='*75}\n")

        model_status = self.load_safe_models()

        # Operational configurations to evaluate
        operational_configurations = [
            ("PaddleOCR_FullPage", "Full-Page PaddleOCR (DBNet + SVTR/CRNN)", "READY"),
            ("Fusion_Confidence_Fallback", "RegionOCRAdapterFusion (Fallback Mode: PaddleOCR single-model)", "READY_FALLBACK_MODE"),
            ("Fusion_LexiconAware_Fallback", "LexiconAwareOCRAdapterFusion (Fallback Mode: PaddleOCR + Medical Lexicon)", "READY_FALLBACK_MODE")
        ]

        # Blocked configurations (explicitly documented as NOT completed OCR evaluations)
        blocked_configurations = {
            "TrOCR_LineSegmented": {
                "description": "TrOCR + LineAwareRegionDetectorV2",
                "status": "BLOCKED",
                "reason": "Host free physical RAM (~1.7 GB) is insufficient to allocate the 1.33 GB TrOCR checkpoint (requires >= 2.5 GB). Loading omitted to protect host stability.",
                "evaluated": False
            },
            "TrOCR_DirectPage_Ablation": {
                "description": "TrOCR Direct Page (Ablation Baseline)",
                "status": "BLOCKED",
                "reason": "Host free physical RAM (~1.7 GB) is insufficient to allocate the 1.33 GB TrOCR checkpoint (requires >= 2.5 GB). Loading omitted to protect host stability.",
                "evaluated": False
            }
        }

        detailed_sample_records = []
        config_aggregates = {}
        total_manifest_samples = len(records)

        for m_key, m_desc, m_stat in operational_configurations:
            config_aggregates[m_key] = {
                "config_key": m_key,
                "description": m_desc,
                "operational_status": m_stat,
                "total_manifest_samples": total_manifest_samples,
                "successful_samples": 0,
                "failed_samples": 0,
                "exact_matches": 0,
                "latencies_ms": [],
                "refs_raw": [],
                "hyps_raw": [],
                "refs_lower": [],
                "hyps_lower": [],
                "errors": []
            }

        # Initialize CSV file incrementally so completed samples are flushed to disk
        csv_path = os.path.join(self.run_dir, "sample_predictions.csv")
        csv_fields = [
            "sample_id", "image_path", "configuration_name", "ground_truth", "predicted_text",
            "cer_raw", "wer_raw", "cer_lower", "wer_lower", "exact_match",
            "adapter_reported_confidence", "latency_ms", "status", "error_message"
        ]
        csv_file = open(csv_path, "w", encoding="utf-8", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        csv_writer.writeheader()
        csv_file.flush()

        try:
            # Run inference across the 17 locked test images
            for rec in records:
                idx = rec["sample_index"]
                sample_id = rec["image_id"]
                img_path = rec["full_path"]
                gt_text = rec["ground_truth"]

                print(f"\n[{idx:02d}/{total_manifest_samples:02d}] Evaluating {sample_id} ({os.path.basename(img_path)})...")

                # Conservative host physical RAM check
                mem_info = get_windows_memory_status()
                avail_phys_mb = mem_info.get("avail_phys_mb", 9999.0)

                img = None
                img_err = None

                if avail_phys_mb < 350.0:
                    img_err = f"SKIPPED_INSUFFICIENT_MEMORY: Host physical RAM is {avail_phys_mb:.1f} MB (< 350 MB threshold)"
                    print(f"       [MEMORY_GUARD] {img_err}")
                else:
                    try:
                        img = cv2.imread(img_path)
                        if img is None:
                            img_err = f"cv2.imread returned None for {img_path}"
                    except (cv2.error, MemoryError, Exception) as e:
                        img = None
                        img_err = f"Image load failed ({type(e).__name__}): {str(e)}"

                if img_err is not None:
                    p_res = {
                        "text": "",
                        "adapter_reported_confidence": 0.0,
                        "latency_ms": 0.0,
                        "status": "ERROR",
                        "error": img_err
                    }
                    f_conf = {
                        "text": "",
                        "adapter_reported_confidence": 0.0,
                        "latency_ms": 0.0,
                        "line_count": 0,
                        "status": "ERROR",
                        "error": img_err
                    }
                    f_lex = {
                        "text": "",
                        "adapter_reported_confidence": 0.0,
                        "latency_ms": 0.0,
                        "line_count": 0,
                        "status": "ERROR",
                        "error": img_err
                    }
                else:
                    # Configuration 1: PaddleOCR Full Page
                    p_res = self.run_paddle_full_page(img_path)
                    # Configurations 2 & 3: Fallback Fusions (Confidence & LexiconAware)
                    f_conf, f_lex = self.run_line_fallback_fusions(img, sample_id)

                results_map = {
                    "PaddleOCR_FullPage": p_res,
                    "Fusion_Confidence_Fallback": f_conf,
                    "Fusion_LexiconAware_Fallback": f_lex
                }

                norm_gt_raw = normalize_text_for_metrics(gt_text)
                norm_gt_lower = norm_gt_raw.lower()

                for m_key, res in results_map.items():
                    agg = config_aggregates[m_key]
                    pred_text = res["text"]
                    latency = res["latency_ms"]
                    err = res["error"]
                    status = res["status"]

                    norm_pred_raw = normalize_text_for_metrics(pred_text)
                    norm_pred_lower = norm_pred_raw.lower()

                    # Strict metric policy:
                    # Failed/skipped samples record empty hypothesis against ground truth reference,
                    # ensuring full-denominator inclusion (penalizing CER/WER; never substitute zero error).
                    agg["refs_raw"].append(norm_gt_raw)
                    agg["refs_lower"].append(norm_gt_lower)
                    agg["hyps_raw"].append(norm_pred_raw if status != "ERROR" else "")
                    agg["hyps_lower"].append(norm_pred_lower if status != "ERROR" else "")

                    if status == "ERROR":
                        agg["failed_samples"] += 1
                        agg["errors"].append(f"{sample_id}: {err}")
                        metrics = compute_sample_metrics(gt_text, "")
                    else:
                        agg["successful_samples"] += 1
                        agg["latencies_ms"].append(latency)
                        metrics = compute_sample_metrics(gt_text, pred_text)
                        agg["exact_matches"] += metrics["exact_match"]

                    rec_entry = {
                        "sample_id": sample_id,
                        "image_path": rec["rel_path"],
                        "configuration_name": m_key,
                        "ground_truth": gt_text,
                        "predicted_text": pred_text,
                        "cer_raw": metrics["cer_raw"],
                        "wer_raw": metrics["wer_raw"],
                        "cer_lower": metrics["cer_lower"],
                        "wer_lower": metrics["wer_lower"],
                        "exact_match": metrics["exact_match"],
                        "adapter_reported_confidence": res.get("adapter_reported_confidence", 0.0),
                        "latency_ms": latency,
                        "status": status,
                        "error_message": err or ""
                    }
                    detailed_sample_records.append(rec_entry)
                    csv_writer.writerow(rec_entry)
                    csv_file.flush()

                    print(f"       -> {m_key:28s} | CER: {metrics['cer_lower']:.3f} | WER: {metrics['wer_lower']:.3f} | Lat: {latency:6.1f}ms | Status: {status}")

                # Explicit per-sample image dereference and garbage collection
                if img is not None:
                    del img
                gc.collect()

        finally:
            csv_file.close()

        # Aggregate Corpus-Level Metrics
        summary = {
            "benchmark_name": "Controlled Memory-Safe OCR Baseline Benchmark (Locked Test Manifest)",
            "timestamp": datetime.now().isoformat(),
            "manifest_file": self.locked_manifest_path,
            "total_manifest_samples": total_manifest_samples,
            "blocked_configurations": blocked_configurations,
            "corpus_metrics": {}
        }

        for m_key, agg in config_aggregates.items():
            succ = agg["successful_samples"]
            fail = agg["failed_samples"]

            if succ > 0:
                corp_cer_raw = float(jiwer.cer(agg["refs_raw"], agg["hyps_raw"]))
                corp_wer_raw = float(jiwer.wer(agg["refs_raw"], agg["hyps_raw"]))
                corp_cer_lower = float(jiwer.cer(agg["refs_lower"], agg["hyps_lower"]))
                corp_wer_lower = float(jiwer.wer(agg["refs_lower"], agg["hyps_lower"]))
                em_rate = round((agg["exact_matches"] / total_manifest_samples) * 100, 2)
                avg_lat = round(float(np.mean(agg["latencies_ms"])), 2)
                med_lat = round(float(np.median(agg["latencies_ms"])), 2)
                p95_lat = round(float(np.percentile(agg["latencies_ms"], 95)), 2)
            else:
                corp_cer_raw = 1.0
                corp_wer_raw = 1.0
                corp_cer_lower = 1.0
                corp_wer_lower = 1.0
                em_rate = 0.0
                avg_lat = 0.0
                med_lat = 0.0
                p95_lat = 0.0

            summary["corpus_metrics"][m_key] = {
                "configuration_description": agg["description"],
                "operational_status": agg["operational_status"],
                "total_manifest_samples": total_manifest_samples,
                "successful_samples": succ,
                "failed_samples": fail,
                "exact_matches": agg["exact_matches"],
                "exact_match_rate_pct": em_rate,
                "corpus_cer_raw": round(corp_cer_raw, 4),
                "corpus_wer_raw": round(corp_wer_raw, 4),
                "corpus_cer_lower": round(corp_cer_lower, 4),
                "corpus_wer_lower": round(corp_wer_lower, 4),
                "latency_mean_ms": avg_lat,
                "latency_median_ms": med_lat,
                "latency_p95_ms": p95_lat,
                "errors": agg["errors"]
            }

        catalogue_eval = self.evaluate_catalogue_retrieval(
            [{"model_name": r["configuration_name"], "predicted_text": r["predicted_text"], "sample_id": r["sample_id"]} for r in detailed_sample_records]
        )

        db_audit = self.verify_database_unmodified()
        summary["database_safety_audit"] = db_audit

        # Finalize artifacts (sample_predictions.csv was already written and flushed incrementally)

        summary_path = os.path.join(self.run_dir, "benchmark_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        cat_path = os.path.join(self.run_dir, "catalogue_retrieval_evaluation.json")
        with open(cat_path, "w", encoding="utf-8") as f:
            json.dump(catalogue_eval, f, indent=2)

        md_path = os.path.join(self.run_dir, "benchmark_report.md")
        self.generate_markdown_report(md_path, summary, catalogue_eval, db_audit)

        print(f"\n[DONE] Controlled Benchmark complete. Artifacts saved to:\n       {self.run_dir}\n")
        return {
            "run_dir": self.run_dir,
            "summary": summary,
            "catalogue": catalogue_eval,
            "db_audit": db_audit
        }

    def generate_markdown_report(
        self,
        filepath: str,
        summary: Dict[str, Any],
        catalogue: Dict[str, Any],
        db_audit: Dict[str, Any]
    ):
        """Generates formatted markdown report summarizing benchmark results."""
        lines = []
        lines.append("# Controlled Safe OCR Baseline Benchmark Report")
        lines.append(f"**Execution Date:** {summary['timestamp']}  ")
        lines.append(f"**Test Manifest:** `{summary['manifest_file']}`  ")
        lines.append(f"**Total Samples:** {summary['total_manifest_samples']}  ")
        lines.append(f"**Database Persistence Status:** `{db_audit['status']}` (Unmodified: {db_audit['unmodified']})  \n")

        lines.append("## 1. Blocked Configurations (Host RAM Constraint)")
        for b_name, b_info in summary["blocked_configurations"].items():
            lines.append(f"- **`{b_name}`**: `{b_info['status']}`")
            lines.append(f"  - **Description:** {b_info['description']}")
            lines.append(f"  - **Reason:** {b_info['reason']}")
            lines.append("  - **Note:** This configuration was not evaluated as a completed OCR run. Its omission reflects host memory constraints, not recognition performance.\n")

        lines.append("## 2. Operational Pipeline Metrics (Locked Test Set)")
        lines.append(
            "| Configuration | Successful | Failed | Exact Match | CER (Lower) | WER (Lower) | Mean Latency | Median Latency | P95 Latency |"
        )
        lines.append(
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )

        for m_key, m_val in summary["corpus_metrics"].items():
            lines.append(
                f"| **{m_key}** | {m_val['successful_samples']}/{m_val['total_manifest_samples']} | "
                f"{m_val['failed_samples']} | "
                f"{m_val['exact_match_rate_pct']:.1f}% | "
                f"**{m_val['corpus_cer_lower']:.4f}** | "
                f"**{m_val['corpus_wer_lower']:.4f}** | "
                f"{m_val['latency_mean_ms']:.1f} ms | "
                f"{m_val['latency_median_ms']:.1f} ms | "
                f"{m_val['latency_p95_ms']:.1f} ms |"
            )

        lines.append("\n## 3. Fallback Configuration Disclosure")
        lines.append(
            "> [!IMPORTANT]\n"
            "> **Fallback Mode Notice:** Both `Fusion_Confidence_Fallback` and `Fusion_LexiconAware_Fallback` "
            "operated in single-model fallback mode because TrOCR was blocked by host RAM constraints. "
            "These results do **NOT** represent genuine two-model consensus or multi-model fusion; "
            "they reflect line-segmented PaddleOCR recognition with rule-based agreement selection and medical lexicon post-processing.\n"
        )

        lines.append("## 4. Exploratory Pharmacy Catalogue Lexical Retrieval")
        lines.append(f"> **Notice:** {catalogue.get('disclaimer', 'Omitted.')}\n")
        if catalogue.get("models"):
            lines.append(
                "| Configuration | Candidate Lines Extracted | Matched Catalogue Items | Lexical Match Rate |"
            )
            lines.append(
                "| :--- | :---: | :---: | :---: |"
            )

            for m_key, m_val in catalogue["models"].items():
                lines.append(
                    f"| **{m_key}** | {m_val['total_candidate_lines']} | "
                    f"{m_val['matched_catalog_items']} | "
                    f"**{m_val['lexical_match_rate_pct']:.2f}%** |"
                )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


if __name__ == "__main__":
    runner = ControlledBaselineBenchmarkRunner()
    runner.execute_controlled_benchmark()
