# Medical Safety Policy

## CRITICAL MEDICAL SAFETY RULE
This is an information extraction and organization tool. It MUST NEVER:
- Prescribe medicines
- Change dosage, frequency, or duration
- Diagnose disease or suggest clinical treatments
- Autonomously replace a prescribed medicine
- Claim clinical interchangeability without verification
- Present uncertain OCR logic as confirmed fact

## Lifecycle Gate
Extracts must graduate via strict user approval:
**OCR Prediction -> Candidate -> Normalization -> KB Matching -> Confidence Rating -> NEEDS_VERIFICATION -> Human Confirmation -> VERIFIED**

Only VERIFIED medicines may surface downstream for generic drug mapping, price comparisons, or nearby pharmacy discovery. Unclear texts trigger fallback states (e.g., low confidence, retake image, unknown).
