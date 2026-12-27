# Indian Domain Transcription Annotation Workflow

## Overview
This UI-driven annotation tool facilitates human reviewers safely entering verified ground-truth transcripts for the 86 Indian-domain samples allocated to `REVIEW/UNUSED`. 

**Critical Mandate:** The 32 end-to-end evaluation targets localized in the `TEST` split are strictly protected and withheld from this application to avert training leakage!

## Workflow Process
1. **Launch:** Start `python scripts/05_indian_transcription_annotation.py` to launch the reviewer UI.
2. **Review Target:** Zoom and inspect handwriting morphology carefully.
3. **Data Entry:**
   - **Transcription:** Enter the literal string observed. Do NOT hallucinate ambiguous texts.
   - **Transcription Status:** Must be one of `VERIFIED`, `UNCERTAIN`, `UNREADABLE`, `NO_TARGET_TEXT`.
   - **Dosage & Frequency:** Copy literal text if available.
4. **PII Safety:** NEVER write PII data identically in the transcription box! Flag `pii_in_target = YES` so the sample gets handled externally by data-privacy specialists.

## Post Processing
Only `VERIFIED` and non-PII-contaminated records will graduate into TrOCR training sets subsequently.
