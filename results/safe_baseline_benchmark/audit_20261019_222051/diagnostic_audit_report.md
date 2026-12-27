# Controlled Baseline Benchmark Diagnostic Audit Report

**Audit Timestamp:** 2026-10-19T22:20:51  
**Audited Run Directory:** `E:\Trocr\results\safe_baseline_benchmark\run_controlled_20261019_221222`  
**Audit Output Directory:** `E:\Trocr\results\safe_baseline_benchmark\audit_20261019_222051`  
**Test Manifest:** `E:\Trocr\phase44a_training_package\manifests\test_manifest_locked.csv`  
**Test Manifest SHA-256:** `457537efe8f2703323ec39e387f99b880ceb69159ee0cfb7769843e63a3f1dc2` (Confirmed Intact)  
**Database Path:** `E:\Trocr\backend\data\persistence\prescriptions.db`  
**Database SHA-256:** `602874a84482f9a9000c4f1a098698233c100bdc90570609361bf18607970545` (Confirmed Untouched)  

---

## 1. Executive Summary & Verification of Corpus Metrics

An independent read-only audit of all 51 prediction records across all 3 configurations was performed. The reported corpus-level CER, WER, and exact match rates in `benchmark_summary.json` were reproduced with zero deviation under the benchmark's documented normalization and Levenshtein metric policies:

| Configuration | Total Samples | Reported CER (Lower) | Recomputed CER (Lower) | Reported WER (Lower) | Recomputed WER (Lower) | Reported Exact Match Rate | Recomputed Exact Match Rate | Recomputed Exact Matches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PaddleOCR_FullPage** | 17 | **0.6902** | **0.6902** | **0.6767** | **0.6767** | **29.41%** | **29.41%** | 5 / 17 |
| **Fusion_Confidence_Fallback** | 17 | **0.9171** | **0.9171** | **0.9978** | **0.9978** | **0.00%** | **0.00%** | 0 / 17 |
| **Fusion_LexiconAware_Fallback** | 17 | **0.9234** | **0.9234** | **1.0011** | **1.0011** | **0.00%** | **0.00%** | 0 / 17 |

Corpus CER and WER correctly include all 17 samples in the denominator. Failed and empty-prediction samples were evaluated with an empty hypothesis `""`, contributing maximum edit distance penalties (1.0) and preventing any inflation of benchmark scores.

---

## 2. Three-Tier Status Reconciliation

The runner binary partitioned sample outcomes into `successful_samples` (12) and `failed_samples` (5). A granular audit of `sample_predictions.csv` reveals three distinct operational states:

1. **`SUCCESS`**: Inference executed without exception and produced non-empty recognized text.
2. **`EMPTY_PREDICTION`**: Inference executed without an unhandled exception, but the model (or line detector) produced an empty string (`""`). Evaluated with CER = 1.0, WER = 1.0.
3. **`ERROR`**: Image read failed during OpenCV buffer allocation (`cv::OutOfMemoryError`). Handled safely by the per-sample exception guard, producing an empty hypothesis with CER = 1.0, WER = 1.0.

### Breakdown by Configuration

| Configuration | `SUCCESS` (Recognized Text) | `EMPTY_PREDICTION` (0 Text Characters) | `ERROR` (OpenCV Memory Failure) | Total Samples |
| :--- | :---: | :---: | :---: | :---: |
| **PaddleOCR_FullPage** | 5 (29.4%) | 7 (41.2%) | 5 (29.4%) | 17 (100%) |
| **Fusion_Confidence_Fallback** | 4 (23.5%) | 8 (47.1%) | 5 (29.4%) | 17 (100%) |
| **Fusion_LexiconAware_Fallback** | 4 (23.5%) | 8 (47.1%) | 5 (29.4%) | 17 (100%) |

---

## 3. Reconciliation of the 5 Exact Matches for PaddleOCR FullPage

Samples `IND_0095`, `IND_0096`, `IND_0098`, `IND_0099`, and `IND_0101` were reported as exact matches (`exact_match = 1`, `cer_lower = 0.0000`, `wer_lower = 0.0000`).

- **Raw String Comparison:** The raw ground-truth transcriptions in `test_manifest_locked.csv` contain line breaks (`\n`), whereas PaddleOCR output separates detected text boxes with single spaces (` `). Direct string comparison `gt == pred` returns `False`.
- **Normalized Comparison:** Under the benchmark's defined normalization function `normalize_text_for_metrics(t)` (which collapses all whitespace `\s+` to `' '` and lowercases):
  - `IND_0095`: 408 normalized characters match identically (CER = 0.0000).
  - `IND_0096`: 123 normalized characters match identically (CER = 0.0000).
  - `IND_0098`: 888 normalized characters match identically (CER = 0.0000).
  - `IND_0099`: 404 normalized characters match identically (CER = 0.0000).
  - `IND_0101`: 211 normalized characters match identically (CER = 0.0000).
- **Provenance Insight:** The ground truth for these 5 clean Indian domain images in `test_manifest_locked.csv` was originally generated via PaddleOCR auto-annotation during package creation. When PaddleOCR is re-run on these images, it predictably reproduces its identical text transcriptions.

---

## 4. Latency Accounting & Measurement Boundaries

The latency values in `sample_predictions.csv` and `benchmark_summary.json` reflect the following timing definitions:

- **PaddleOCR FullPage:** Measures elapsed time of `self.paddle.predict(img_path)`. PaddleOCR reads the image and performs detection + CRNN/SVTR recognition internally.
- **Fusion Fallbacks:** Measures elapsed time of `LineAwareRegionDetectorV2.detect_regions()` + slicing candidate crops + `PaddleOCR.predict(crop)` for each line + candidate agreement selection.
- **Timing Exclusions:** Latency does **not** include outer host RAM checks (`get_windows_memory_status`), outer `cv2.imread()`, metric calculation, or disk I/O.
- **Denominator Handling in Reported Mean Latency:**
  - For `ERROR` samples, latency was recorded as `0.0 ms`.
  - In `run_controlled_baseline_benchmark.py`, `agg["latencies_ms"].append(latency)` is executed inside the `else:` branch (`status != "ERROR"`).
  - Consequently, the reported `latency_mean_ms` (913.8 ms for PaddleOCR, 3403.07 ms for Fallback) was averaged over the **12 non-error samples only**.
  - If averaged across all 17 samples, the mean latency is **645.04 ms** (PaddleOCR) and **2402.17 ms** (Fallback).

---

## 5. Evidence-Based Root Cause Analysis

### A. Memory Allocation Failures (5 samples: IND_0106, IND_0107, IND_0109, IND_0110, IND_0112)
- In all 5 cases, `cv2.imread()` threw `cv::OutOfMemoryError`.
- The exact requested byte sizes in the error logs correspond precisely to `width * height * 3` bytes of uncompressed 24-bit BGR image data:
  - `IND_0106`: 1042 x 720 x 3 = 2,250,720 bytes (2.25 MB)
  - `IND_0107`: 588 x 876 x 3 = 1,545,264 bytes (1.55 MB)
  - `IND_0109`: 1568 x 2782 x 3 = 13,086,528 bytes (13.09 MB)
  - `IND_0110`: 668 x 944 x 3 = 1,891,776 bytes (1.89 MB)
  - `IND_0112`: 2160 x 3038 x 3 = 19,686,240 bytes (19.69 MB)
- On an 8 GB host with ~1.6 GB available physical RAM, cumulative C++ memory pools in PaddlePaddle and OpenCV fragmented process memory, preventing the Windows allocator from committing contiguous buffers for these bitmaps.

### B. Empty Predictions (7 samples: IND_0103, IND_0104, IND_0111, IND_0115, IND_0116, IND_0117, IND_0118)
- Images were successfully read into memory by OpenCV without an exception.
- PaddleOCR completed execution abnormally fast (8.0 ms to 107.0 ms, compared to 1250–3850 ms for successful recognitions).
- In `phase45_region_first/models/paddleocr/paddle_adapter.py`, lines 26–38 wrap `self.ocr_engine.ocr(image_input, cls=True)` in a bare `try...except Exception:` block that returns `("", 0.0)`.
- If Paddle's C++ detection engine encountered internal memory limits or failed to find text proposals on these images, the adapter returned an empty string without raising an outer exception.
- For `IND_0101`, PaddleOCR FullPage succeeded (1672.8 ms, exact match), but the fallback fusion produced `EMPTY_PREDICTION` because `LineAwareRegionDetectorV2` detected 0 candidate crops meeting the minimum dimensions (`>= 5x10`).

---

## 6. Documented Inconsistencies

1. **`successful_samples` Label Ambiguity:**
   `benchmark_summary.json` groups `EMPTY_PREDICTION` into `successful_samples` because `status != "ERROR"`. A more transparent schema would report `recognized_samples: 5`, `empty_samples: 7`, and `error_samples: 5`.
2. **Latency Mean Denominator:**
   The reported `latency_mean_ms` excludes the 5 error samples from its denominator without explicit disclosure in `benchmark_report.md`.
3. **Exact Match Whitespace Semantics:**
   `exact_match` measures normalized lowercase strings (`re.sub(r'\s+', ' ', t).strip().lower()`). Raw strings differ by newline vs space tokens.
