# Indian Domain Verified Annotation Workflow

## Overview
Phase 4H-INDIA-H operationalizes our strictly-validated AI-augmented transcription tool over the remaining 86 eligible unannotated Indian-domain raw images (`REVIEW/UNUSED` pool).

## Strict Validations
Before any data persists downstream to TrOCR workflows, it must clear the new Quality Control gate:
1. `reviewer_verified` cannot default to `YES` unless explicitly enabled alongside a strict `VERIFIED` status label.
2. Verified records cannot have string-empty `final_transcription` bounds.
3. Protected Test evaluations (`TEST` split) are locked from UI invocation avoiding unintended target leak.

## Review Metrics
All reviewer progress increments to `results/indian_domain/annotation_progress.json` safely tracking the exact delta between raw PaddleOCR heuristic inferences (`ocr_suggestion`), string manipulations (`human_corrected_transcription`), and the eventual dataset baseline (`final_transcription`).
