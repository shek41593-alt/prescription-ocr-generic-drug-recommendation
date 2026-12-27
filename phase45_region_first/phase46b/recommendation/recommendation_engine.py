"""
Phase 46B Generic Equivalence & Conservative Recommendation Engine
"""
import re
from typing import Dict, Any, List

class SafetyGate46B:
    def validate_candidate(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        comp_match = candidate.get("composition_match", "COMPOSITION_UNKNOWN")
        strength_match = candidate.get("strength_match", "STRENGTH_UNKNOWN")
        form_match = candidate.get("dosage_form_match", "FORM_UNKNOWN")
        similarity = candidate.get("name_similarity", 0.0)
        has_explicit_kb = candidate.get("has_explicit_kb_mapping", False)
        
        # 1. Immediate Rejection on explicit mismatches
        if comp_match == "COMPOSITION_MISMATCH" or strength_match == "STRENGTH_MISMATCH" or form_match == "FORM_MISMATCH":
            return {
                "decision": "REJECTED",
                "reason": f"Explicit mismatch detected (comp: {comp_match}, strength: {strength_match}, form: {form_match})",
                "requires_human_review": False
            }
            
        # 2. Rejection if name similarity is too low or no candidate exists
        if similarity < 0.60 or candidate.get("brand_name") == "UNKNOWN":
            return {
                "decision": "NO_VALID_CANDIDATE",
                "reason": "Low string similarity or candidate missing in KB",
                "requires_human_review": False
            }
            
        # 3. Confirmation requires explicit mapping AND matching composition/strength (if present)
        if has_explicit_kb and similarity >= 0.90 and comp_match in ["COMPOSITION_MATCH", "COMPOSITION_UNKNOWN"] and strength_match in ["STRENGTH_MATCH", "STRENGTH_UNKNOWN"]:
            if strength_match == "STRENGTH_UNKNOWN" or form_match == "FORM_UNKNOWN":
                return {
                    "decision": "HUMAN_VERIFICATION_REQUIRED",
                    "reason": "Explicit KB mapping present, but strength or dosage form is UNKNOWN in KB",
                    "requires_human_review": True
                }
            return {
                "decision": "CONFIRMED_GENERIC",
                "reason": "Explicit KB mapping with valid composition and strength match",
                "requires_human_review": False
            }

        # 4. Fallback for ambiguous or single-evidence matches
        return {
            "decision": "HUMAN_VERIFICATION_REQUIRED",
            "reason": "Candidate requires verification due to missing strength/dosage form or partial confidence",
            "requires_human_review": True
        }

class RecommendationEngine:
    def __init__(self, kb_path: str = "phase45_region_first/phase46a/data/manifests/normalized_medicine_kb.csv"):
        import pandas as pd
        self.kb_df = pd.read_csv(kb_path) if pd.io.common.file_exists(kb_path) else None
        self.safety_gate = SafetyGate46B()

    def parse_strength(self, text: str) -> str:
        match = re.search(r'(\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|i\.u\.|iu))', text, re.IGNORECASE)
        if match:
            return match.group(1).replace(" ", "").lower()
        match_digits = re.search(r'\b(\d{3,4})\b', text)
        if match_digits:
            return f"{match_digits.group(1)}mg"
        return "UNKNOWN"

    def evaluate_ocr_text(self, ocr_text: str, ocr_confidence: float = 0.85) -> Dict[str, Any]:
        if not ocr_text or self.kb_df is None:
            return {
                "ocr_candidate": ocr_text,
                "decision": "NO_VALID_CANDIDATE",
                "reason": "OCR text empty or KB uninitialized",
                "price": "PRICE_DATA_UNAVAILABLE"
            }

        ocr_clean = ocr_text.strip().lower()
        ocr_strength = self.parse_strength(ocr_text)

        best_match = None
        max_sim = 0.0

        for _, row in self.kb_df.iterrows():
            brand = str(row["brand_name"]).strip()
            generic = str(row["generic_name"]).strip()
            aliases = [brand.lower(), generic.lower()]
            
            for alias in aliases:
                sim = 1.0 if alias in ocr_clean else 0.0
                if alias and alias in ocr_clean and len(alias) > 2:
                    sim = max(sim, len(alias) / float(len(ocr_clean)))
                if sim > max_sim:
                    max_sim = sim
                    best_match = row

        if best_match is None or max_sim < 0.30:
            return {
                "ocr_candidate": ocr_text,
                "decision": "NO_VALID_CANDIDATE",
                "reason": "No matching brand or generic found in KB",
                "price": "PRICE_DATA_UNAVAILABLE"
            }

        kb_brand = str(best_match["brand_name"])
        kb_generic = str(best_match["generic_name"])
        kb_comp = str(best_match["composition"])
        
        # Strength matching logic
        strength_match = "STRENGTH_UNKNOWN"
        if ocr_strength != "UNKNOWN" and best_match["strength_value"] != "UNKNOWN":
            if ocr_strength == str(best_match["strength_value"]).lower():
                strength_match = "STRENGTH_MATCH"
            else:
                strength_match = "STRENGTH_MISMATCH"

        candidate_info = {
            "ocr_text": ocr_text,
            "brand_name": kb_brand,
            "generic_name": kb_generic,
            "composition": kb_comp,
            "ocr_strength": ocr_strength,
            "kb_strength": str(best_match["strength_value"]),
            "ocr_dosage_form": "UNKNOWN",
            "kb_dosage_form": str(best_match["dosage_form"]),
            "name_similarity": round(max_sim, 3),
            "composition_match": "COMPOSITION_MATCH" if kb_generic != "UNKNOWN" else "COMPOSITION_UNKNOWN",
            "strength_match": strength_match,
            "dosage_form_match": "FORM_UNKNOWN",
            "has_explicit_kb_mapping": True,
            "ocr_confidence": ocr_confidence
        }

        gate_res = self.safety_gate.validate_candidate(candidate_info)
        candidate_info.update(gate_res)
        candidate_info["price"] = "PRICE_DATA_UNAVAILABLE"
        return candidate_info
