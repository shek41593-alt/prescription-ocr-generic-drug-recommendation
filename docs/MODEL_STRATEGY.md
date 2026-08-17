# Model Strategy

## Experimental Principle
All decisions must respect the engineering loop:
IMPLEMENT -> TEST -> MEASURE -> ANALYZE -> DECIDE -> NEXT PHASE
Model decisions will be based exclusively on measured results, not intuition or hype.

## Baseline & Competitors
The recognition research will empirically compare:
1. EasyOCR Baseline
2. Tesseract Baseline
3. Pretrained TrOCR
4. Fine-tuned TrOCR
5. Optional CRNN/CTC (if experimentally justified)
6. Optional hybrid approaches

## Progression
All extraction targets begin as candidates. The system will initially utilize deterministic region detection (via OpenCV) before exploring pretrained detectors (Roboflow) or custom locators. TrOCR will not be blindly assumed superior to EasyOCR.
