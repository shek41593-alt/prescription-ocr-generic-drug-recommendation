# Project Specification

## Objective
The final product is a web-based, mobile-responsive/PWA AI Prescription Reader & Analyzer. It processes both handwritten and printed prescriptions subject to technical feasibility, extracting essential structures and medicine candidates for strict human verification.

## Scope

### In Scope
1. Prescription image upload & camera capture (mobile-responsive UI).
2. Image quality assessment and preprocessing.
3. Text, word, line, and medicine-region detection.
4. OCR for handwritten and printed text.
5. Prescription field and medicine-name extraction.
6. Medicine abbreviation normalization & fuzzy matching against a KB.
7. Strict human verification/editing workflow.
8. Generic medicine info & price comparison.
9. Current-location pharmacy discovery (geolocation).
10. Prescription history & searchable saved prescriptions.
11. Quantitative OCR evaluation & validation on a dedicated blind test set.

### Out of Scope (Initial Version / Future Work)
1. Native Android/iOS applications.
2. ABHA/ABDM or Hospital EMR integration.
3. Autonomous diagnosis, treatment recommendation, or clinical decision making.
4. Autonomous prescription modification or medicine substitution.
5. Medical risk scoring.
