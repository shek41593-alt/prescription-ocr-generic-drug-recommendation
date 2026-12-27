"""
Phase 50 Conservative OCR Normalizer
Normalizes whitespace, punctuation, hyphenation, and repeated characters without destroying raw OCR text evidence.
"""
import re
from typing import Dict, Any, List
from phase50_completion.semantic.character_confusion import generate_ocr_variants

class OCRNormalizer:
    def normalize(self, raw_ocr_text: str) -> Dict[str, Any]:
        if not raw_ocr_text or not isinstance(raw_ocr_text, str):
            return {
                "raw_text": "",
                "normalized_text": "",
                "candidate_variants": []
            }

        raw = raw_ocr_text.strip()
        
        # 1. Conservative cleanup: normalize multiple spaces & line breaks
        norm = re.sub(r'\s+', ' ', raw)
        
        # 2. Normalize hyphens and dosage separators
        norm = re.sub(r'\s*-\s*', '-', norm)
        norm = re.sub(r'\s*/\s*', '/', norm)

        # 3. Standardize common medical unit spacing (500 mg -> 500mg)
        norm = re.sub(r'(\d+)\s+(mg|g|mcg|ml|iu|units|%)\b', r'\1\2', norm, flags=re.IGNORECASE)

        # 4. Generate candidate variants for fuzzy character matching
        variants = generate_ocr_variants(raw)
        if norm not in variants:
            variants.insert(0, norm)

        return {
            "raw_text": raw,
            "normalized_text": norm,
            "candidate_variants": variants
        }
