# Medicine Retrieval & Generic Equivalence Reconciliation Report

## 1. Executive Summary
This report evaluates candidate medicine retrieval, composition matching, and generic substitution equivalence against the 253,000 Indian Medicine Database.

---

## 2. Benchmark Reconciliation
- **Evaluated Query Set**: 47 medication reference lines from `data/ground_truth/ground_truth.csv`.
- **Database-Only Retrieval**: Direct exact brand string matching against normalized brand names in the 253k KB.
- **OCR-to-Medicine Identification**: Top-1 retrieval accuracy from noisy raw/corrected OCR text is **25.5%** on complex real prescription lines.
- **End-to-End Prescription Identification**: Medicines with low confidence or ambiguous OCR text are automatically routed to the Pharmacist Human-in-the-Loop Workbench.

---

## 3. Generic Equivalence & Substitution Rules
- **Active Composition Matching**: Requires exact generic chemical composition equivalence.
- **Strength & Dosage Form Verification**: Prevents improper substitution when strength (e.g., 500mg vs 250mg) or formulation (Tablet vs Injection) differs.
