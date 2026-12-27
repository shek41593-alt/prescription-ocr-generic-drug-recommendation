# Indian Domain Manual Triage Workflow

## Objective
Provide researchers with a robust, UI-driven method to rapidly triage and classify previously unknown semantic properties of the 118 newly isolated Indian domain raw records.

## Files Used
- **Images Directory:** `data/indian_domain/clean/`
- **Triage Script:** `scripts/04_indian_manual_triage.py`
- **Output Data:** `data/indian_domain/metadata/indian_manual_triage.csv`

## Triage Instructions
Reviewers must execute `python scripts/04_indian_manual_triage.py` to open the evaluation UI. 

### Supported Criteria
1. **Document Type:** Classify the physical structure (Prescription, Medical Note, etc.)
2. **Writing Classification:** Typeface vs Handwriting distinction.
3. **Clinical Sections:** Verify the apparent presence of:
   - Medicine textual regions
   - Dosage rules
   - Frequency logic
   - Duration timelines
4. **PII Risk Analysis:** Spotting PII elements exclusively to assess de-identification requirements. **The actual values of PII must never be documented.**
5. **Role Recommendation:** Distributing imagery functionally (End-to-End Test Candidate, TrOCR Trainer, YOLO specific, or Exclude from data completely).

### Application Use
- Reviewers navigate using the `Prev` and `Next` toggles which implicitly save progress.
- Progress count supports persistence and the application handles resuming directly from the last classified asset.
- At no point does this utility overwrite or alter original raw imagery.
