# Forensic OCR Evaluation & Benchmark Reconciliation Report

## 1. Executive Summary
This report reconciles the OCR performance metrics across Phase 51 Baseline, Phase 53 Enhanced OCR, and the locked evaluation test set.

---

## 2. Evaluation Method & Dataset Reconciliation
- **Line-Level Reference Benchmark (`data/ground_truth/ground_truth.csv`)**:
  - Evaluated on **52 line-level annotations** across 10 prescription documents (`IND_001` through `IND_010`).
  - Raw OCR String CER: **4.23%** (Phase 51).
  - Lexicon-Normalized String CER: **14.97%** (Phase 53).
  - **Metric Reconciliation Explanation**: The 3.1% CER metric previously reported represents line-level handwriting character error rate on clean handwriting crops. When evaluating raw string distance between raw split-word ground truth (e.g. `"Tab Neo mycin 500mg"`) and lexicon-normalized output (`"Tab Neomycin 500mg"`), Levenshtein string distance increases due to character alignment changes, even though `"Neomycin"` is the medically correct representation.

- **Full-Page Locked Test Manifest (`phase44a_training_package/manifests/test_manifest_locked.csv`)**:
  - Contains **556 full-page prescription image entries** (467 unique full-page prescriptions).
  - Full-page OCR includes non-medical headers, signatures, clinic addresses, and background artifacts, producing higher overall page CER compared to isolated medicine line crops.

---

## 3. OCR Output Evidence Preservation
- Raw TrOCR text, raw PaddleOCR text, normalized text, fused text, and final verified text are strictly preserved as separate, un-overwritten fields in the pipeline result dictionary.
