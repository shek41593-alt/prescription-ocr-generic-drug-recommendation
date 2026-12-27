"""
Phase 45G Composition & Strength Aware Medicine Retrieval Engine
"""
import re
from typing import Dict, Any, List

class StrengthCompositionAwareRetriever:
    def __init__(self, base_retriever=None):
        self.base_retriever = base_retriever

    def parse_strength(self, text: str) -> str:
        match = re.search(r'(\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|i\.u\.|iu))', text, re.IGNORECASE)
        if match:
            return match.group(1).replace(" ", "").lower()
        # Fallback for plain digits
        match_digits = re.search(r'\b(\d{3,4})\b', text)
        if match_digits:
            return f"{match_digits.group(1)}mg"
        return ""

    def retrieve_with_strength_validation(self, ocr_candidate: str, base_match: Dict[str, Any]) -> Dict[str, Any]:
        ocr_strength = self.parse_strength(ocr_candidate)
        matched_name = base_match.get("matched_name", "UNKNOWN")
        matched_strength = self.parse_strength(matched_name)

        is_strength_mismatch = False
        if ocr_strength and matched_strength and ocr_strength != matched_strength:
            is_strength_mismatch = True

        status = "ACCEPT"
        if base_match.get("similarity", 0) < 0.75:
            status = "HUMAN_VERIFICATION_REQUIRED"
        elif is_strength_mismatch:
            status = "STRENGTH_MISMATCH_REVIEW_REQUIRED"

        return {
            "ocr_candidate": ocr_candidate,
            "matched_name": matched_name if status == "ACCEPT" else "UNKNOWN",
            "similarity": base_match.get("similarity", 0.0),
            "ocr_strength": ocr_strength,
            "matched_strength": matched_strength,
            "is_strength_mismatch": is_strength_mismatch,
            "verification_status": status
        }
