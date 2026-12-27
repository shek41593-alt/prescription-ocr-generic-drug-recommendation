"""
Phase 50 Conservative Medicine Line Detector
Classifies line text into MEDICINE, NON_MEDICINE, or UNCERTAIN using multi-signal pharmaceutical heuristics.
Prevents non-medicine lines (Comments, empid, headers, addresses) from reaching the retrieval engine.
"""
import re
from typing import Dict, Any

MEDICINE_DOSAGE_FORMS = [
    r"\b(tab|tablet|tablets|cap|capsule|capsules|inj|injection|injections|syr|syrup|soln|solution|ointment|cream|gel|drop|drops|suspension|lotion|powder|spray|patch|respules)\b"
]

STRENGTH_PATTERNS = [
    r"\b\d+(?:\.\d+)?\s*(mg|g|mcg|ml|iu|units|%)\b",
    r"\b\d{2,4}\b"  # e.g., 650, 500, 625, 400
]

FREQUENCY_PATTERNS = [
    r"\b(once|twice|thrice|daily|bd|tds|qid|od|hs|sos|stat|after food|before food|1-0-1|1-1-1|0-0-1|1-0-0)\b"
]

NON_MEDICINE_NOISE_PATTERNS = [
    r"\b(comments?|empid|doctor|dr\.|hospital|clinic|street|road|highway|pin|phone|date|age|sex|signature|page|total|rs\.|inr)\b"
]

class MedicineLineDetector:
    def classify_line(self, line_text: str) -> Dict[str, Any]:
        if not line_text or not line_text.strip():
            return {
                "classification": "NON_MEDICINE",
                "confidence": 1.0,
                "reason": "EMPTY_TEXT"
            }

        txt = line_text.strip()
        txt_lower = txt.lower()

        # 1. Check explicit noise / non-medicine section markers
        for noise_pat in NON_MEDICINE_NOISE_PATTERNS:
            if re.search(noise_pat, txt_lower):
                return {
                    "classification": "NON_MEDICINE",
                    "confidence": 0.95,
                    "reason": f"MATCHED_NOISE_PATTERN: '{noise_pat}'"
                }

        # 2. Check medicine signals
        has_form = any(re.search(pat, txt_lower) for pat in MEDICINE_DOSAGE_FORMS)
        has_strength = any(re.search(pat, txt_lower) for pat in STRENGTH_PATTERNS)
        has_freq = any(re.search(pat, txt_lower) for pat in FREQUENCY_PATTERNS)

        if has_form and (has_strength or has_freq):
            return {
                "classification": "MEDICINE",
                "confidence": 0.95,
                "reason": "HIGH_CONFIDENCE_DOSAGE_AND_STRENGTH_PATTERN"
            }
        elif has_form or has_strength:
            return {
                "classification": "MEDICINE",
                "confidence": 0.75,
                "reason": "SINGLE_MEDICINE_SIGNAL_PRESENT"
            }
        elif len(txt_lower.split()) <= 4 and txt_lower[0].isupper() and not txt_lower.isdigit():
            # Potential single brand or drug name
            return {
                "classification": "UNCERTAIN",
                "confidence": 0.50,
                "reason": "SHORT_PROPRIETARY_NAME_CANDIDATE"
            }
        else:
            return {
                "classification": "NON_MEDICINE",
                "confidence": 0.85,
                "reason": "NO_MEDICINE_SIGNALS_FOUND"
            }
