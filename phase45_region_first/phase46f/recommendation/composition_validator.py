"""
Phase 46F Composition Validator Module
"""
import re
from typing import Dict, Any

class CompositionValidator:
    def validate(self, target_comp: str, candidate_comp: str) -> Dict[str, Any]:
        if not target_comp or not candidate_comp or target_comp == "UNKNOWN" or candidate_comp == "UNKNOWN":
            return {
                "status": "COMPOSITION_UNKNOWN",
                "is_compatible": False,
                "reason": "Composition is missing or UNKNOWN"
            }

        t_norm = set(re.findall(r'\b[a-zA-Z]{3,}\b', target_comp.lower()))
        c_norm = set(re.findall(r'\b[a-zA-Z]{3,}\b', candidate_comp.lower()))

        if t_norm == c_norm and len(t_norm) > 0:
            return {
                "status": "COMPOSITION_MATCH",
                "is_compatible": True,
                "reason": "Active ingredients match exactly"
            }

        if t_norm.issubset(c_norm) or c_norm.issubset(t_norm):
            return {
                "status": "COMPOSITION_PARTIAL_MATCH",
                "is_compatible": False,
                "reason": "Combination ingredient mismatch"
            }

        return {
            "status": "COMPOSITION_MISMATCH",
            "is_compatible": False,
            "reason": "Active ingredients differ completely"
        }
