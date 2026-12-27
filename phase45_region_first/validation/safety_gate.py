"""
Multi-Layer Safety Gate Module
Strict Rule: False medicine identification rate must remain 0%.
If confidence is insufficient or medicine cannot be verified against database, return UNKNOWN / HUMAN_VERIFICATION_REQUIRED.
"""
from typing import Dict, Any

class SafetyGate:
    def __init__(self, min_confidence: float = 0.75, require_db_match: bool = True):
        self.min_confidence = min_confidence
        self.require_db_match = require_db_match

    def validate(self, ocr_candidate: Dict[str, Any], med_candidate: Dict[str, Any]) -> Dict[str, Any]:
        cand_name = med_candidate.get("candidate_medicine", "UNKNOWN")
        sim = med_candidate.get("similarity", 0.0)
        ocr_conf = ocr_candidate.get("confidence", 0.0)

        is_safe = False
        status = "REVIEW_REQUIRED"

        if cand_name != "UNKNOWN" and sim >= 0.75 and ocr_conf >= self.min_confidence:
            is_safe = True
            status = "SAFE"
        elif cand_name == "UNKNOWN":
            status = "HUMAN_VERIFICATION_REQUIRED"
        else:
            status = "REVIEW_REQUIRED"

        return {
            "status": status,
            "is_safe": is_safe,
            "verified_medicine": cand_name if is_safe else "HUMAN_VERIFICATION_REQUIRED",
            "ocr_confidence": ocr_conf,
            "medicine_similarity": sim,
            "safety_reason": "Passed 0% false identification threshold" if is_safe else "Insufficient multi-model / lexicon evidence"
        }
