"""
Phase 46F Generic Substitution Engine Module
"""
from typing import Dict, Any, List
from phase45_region_first.phase46f.recommendation.composition_validator import CompositionValidator
from phase45_region_first.phase46f.retrieval.medicine_index import MedicineIndex

class GenericSubstitutionEngine:
    def __init__(self, index: MedicineIndex = None):
        self.index = index if index else MedicineIndex()
        self.comp_validator = CompositionValidator()

    def evaluate_substitution(self, ocr_candidate: str, ocr_strength: str = "UNKNOWN", ocr_dosage_form: str = "UNKNOWN", *args, **kwargs) -> Dict[str, Any]:
        retrieved = self.index.search_medicine(ocr_candidate, top_k=5)
        if not retrieved:
            return {
                "prescription_medicine": ocr_candidate,
                "substitution_status": "NO_VALID_GENERIC",
                "reason": "No candidate product found in Indian Medicine KB",
                "selected_product": None,
                "requires_human_review": False
            }

        target_product = retrieved[0]
        comp = str(target_product.get("composition", "UNKNOWN"))

        # Evaluate equivalence candidates
        compatible_cands = []
        for cand in retrieved:
            c_comp = str(cand.get("composition", "UNKNOWN"))
            comp_res = self.comp_validator.validate(comp, c_comp)
            
            c_strength = str(cand.get("strength_value", "UNKNOWN"))
            c_form = str(cand.get("dosage_form", "UNKNOWN"))

            str_match = "STRENGTH_UNKNOWN"
            if ocr_strength != "UNKNOWN" and c_strength != "UNKNOWN":
                str_match = "STRENGTH_MATCH" if ocr_strength.lower() in c_strength.lower() or c_strength.lower() in ocr_strength.lower() else "STRENGTH_MISMATCH"

            form_match = "FORM_UNKNOWN"
            if ocr_dosage_form != "UNKNOWN" and c_form != "UNKNOWN":
                form_match = "FORM_MATCH" if ocr_dosage_form.lower() in c_form.lower() or c_form.lower() in ocr_dosage_form.lower() else "FORM_MISMATCH"

            if comp_res["is_compatible"] and str_match != "STRENGTH_MISMATCH" and form_match != "FORM_MISMATCH":
                compatible_cands.append(cand)

        if not compatible_cands:
            return {
                "prescription_medicine": ocr_candidate,
                "substitution_status": "REJECTED",
                "reason": "Explicit composition, strength, or dosage form mismatch detected",
                "selected_product": None,
                "requires_human_review": False
            }

        # Select target product
        best_cand = compatible_cands[0]
        if ocr_strength == "UNKNOWN" or str(best_cand.get("dosage_form", "UNKNOWN")) == "UNKNOWN":
            return {
                "prescription_medicine": ocr_candidate,
                "identified_brand": best_cand.get("brand_name"),
                "generic_name": best_cand.get("generic_name"),
                "substitution_status": "HUMAN_VERIFICATION_REQUIRED",
                "reason": "Candidate compatible but strength or dosage form incomplete in KB",
                "selected_product": best_cand,
                "requires_human_review": True
            }

        return {
            "prescription_medicine": ocr_candidate,
            "identified_brand": best_cand.get("brand_name"),
            "generic_name": best_cand.get("generic_name"),
            "substitution_status": "CONFIRMED_GENERIC",
            "reason": "Explicit composition, strength, and dosage form verified in KB",
            "selected_product": best_cand,
            "requires_human_review": False
        }
