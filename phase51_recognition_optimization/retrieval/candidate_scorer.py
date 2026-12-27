"""
Phase 51 & 55 Transparent Candidate Scorer & Hard Safety Gate
Constructs explicit component score breakdown objects and applies evidence-based safety validation rules.
Prevents automated approval when Gemini instruction hallucinations, multi-medicine line ambiguity,
or engine conflicts are detected.
"""
from typing import Dict, Any, List

class CandidateScorer:
    def score_candidate(
        self,
        query_text: str,
        candidate_rec: Dict[str, Any],
        component_scores: Dict[str, Any],
        phonetic_score: float = 0.0,
        context_score: float = 1.0,
        has_unsupported_instructions: bool = False,
        is_multi_medicine_line: bool = False,
        ocr_conflict: bool = False
    ) -> Dict[str, Any]:
        
        brand_score = float(component_scores.get("brand_similarity", 0.0))
        generic_score = float(component_scores.get("generic_similarity", 0.0))
        char_ngram_score = float(component_scores.get("character_ngram_similarity", 0.0))
        comp_score = float(component_scores.get("composition_similarity", 0.0))
        
        strength_val = component_scores.get("strength_similarity", "NOT_AVAILABLE")
        strength_score = 1.0 if strength_val == 1.0 else (0.0 if strength_val == 0.0 else 0.5)

        form_val = component_scores.get("dosage_form_similarity", "NOT_AVAILABLE")
        form_score = 1.0 if form_val == 1.0 else (0.0 if form_val == 0.0 else 0.5)
        
        route_score = 0.5  # Default compatible oral route
        
        # Base overall composite score calculation
        overall_score = float(component_scores.get("final_score", 0.0))
        
        score_object = {
            "candidate": candidate_rec.get("brand_name", candidate_rec.get("normalized_brand_name", "")),
            "overall_score": round(overall_score, 4),
            "brand_score": round(brand_score, 4),
            "generic_score": round(generic_score, 4),
            "char_ngram_score": round(char_ngram_score, 4),
            "phonetic_score": round(phonetic_score, 4),
            "composition_score": round(comp_score, 4),
            "strength_score": round(strength_score, 4),
            "form_score": round(form_score, 4),
            "route_score": round(route_score, 4),
            "context_score": round(context_score, 4)
        }

        # Step 9 Hard Safety Gate Policy Enforcement
        safety_decision = "HUMAN_VERIFICATION_REQUIRED"
        requires_review = True
        reason = ""

        if has_unsupported_instructions:
            safety_decision = "UNSUPPORTED_INSTRUCTION_GENERATED"
            requires_review = True
            reason = "Gemini generated instruction (frequency/timing/route) not supported by source OCR text. Pharmacist review required."
        elif is_multi_medicine_line:
            safety_decision = "MULTI_MEDICINE_LINE_AMBIGUITY"
            requires_review = True
            reason = "Multiple medicine fragments detected in a single OCR line. Pharmacist review required."
        elif ocr_conflict:
            safety_decision = "OCR_ENGINE_DISAGREEMENT"
            requires_review = True
            reason = "TrOCR and PaddleOCR engines produced conflicting medicine transcriptions. Pharmacist review required."
        elif overall_score < 0.65:
            safety_decision = "LOW_CONFIDENCE_CANDIDATES"
            requires_review = True
            reason = f"Low composite confidence score ({overall_score:.4f} < 0.65). Pharmacist verification required."
        elif 0.65 <= overall_score <= 0.85:
            safety_decision = "HUMAN_VERIFICATION_REQUIRED"
            requires_review = True
            reason = f"Moderate confidence score ({overall_score:.4f} <= 0.85). Pharmacist verification required."
        else: # overall_score > 0.85
            if strength_val == 0.0:
                safety_decision = "STRENGTH_MISMATCH_REVIEW_REQUIRED"
                requires_review = True
                reason = "Strength Conflict: OCR strength differs from database entry."
            elif form_val == 0.0:
                safety_decision = "DOSAGE_FORM_MISMATCH_REVIEW_REQUIRED"
                requires_review = True
                reason = "Dosage Form Conflict: OCR dosage form differs from database entry."
            else:
                safety_decision = "CANDIDATE_ELIGIBLE_FOR_RECOMMENDATION"
                requires_review = False
                reason = "High confidence (>0.85) and full evidence compatibility verified."

        return {
            "score_breakdown": score_object,
            "safety_decision": safety_decision,
            "requires_human_review": requires_review,
            "reason": reason
        }
