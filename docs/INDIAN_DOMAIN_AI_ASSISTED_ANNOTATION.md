# Indian Domain AI-Assisted Annotation Workflow

## Overview
Replaces the pure manual transcription workflow with an OCR/AI-assisted UI. The AI automatically prefills suggested fields (transcription, dosage, frequency) based on visual inference, drastically speeding up human review. 

**STRICT PROJECT RULE:** AI output is **NOT** automatic ground truth. No models are being trained with raw AI outputs. Only samples actively flagged as `reviewer_verified = YES` alongside a `VERIFIED` status are cleared for future subsets.

## Protection Constraints
- **Test Set Protection:** The 32 end-to-end evaluation targets strictly remain invisible and isolated from this workflow to avoid target leakage into the AI's heuristic scope.
- **PII Scrubbing:** If the target AI transcription inadvertently exposes PII, do NOT save it down verbatim. The reviewer must flag `PII IN TARGET TEXT: YES`.

## Usage
1. Open the UI via `python scripts/05_indian_transcription_annotation.py`.
2. Inspect the pre-filled AI suggestions.
3. If accurate: Click `[Accept Suggestion]`.
4. If inaccurate: Edit the text box appropriately, then hit `[Edit & Verify]`.
5. If impossible to confirm exactly: `[Mark Uncertain]` or `[Mark Unreadable]`.
