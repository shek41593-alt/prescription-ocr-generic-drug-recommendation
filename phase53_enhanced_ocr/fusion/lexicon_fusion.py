"""
Phase 53 Lexicon-Aware OCR Adapter Fusion Engine
Combines predictions from TrOCR and PaddleOCR, applying medical lexicon scoring and token alignment.
"""
from typing import List, Dict, Any
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor

class LexiconAwareOCRAdapterFusion:
    def __init__(self):
        self.lexicon = MedicalLexiconPostProcessor()

    def fuse_predictions(self, model_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid_outputs = [m for m in model_outputs if m.get("text") and m.get("status") == "READY"]

        if not valid_outputs:
            return {
                "candidate": "",
                "agreement_score": 0.0,
                "supporting_models": [],
                "status": "UNKNOWN",
                "agreement_status": "NO_PREDICTIONS"
            }

        # 1. Lexicon-correct each model output
        evaluated_candidates = []
        for m in valid_outputs:
            m_name = m.get("model_name", "UNKNOWN_MODEL")
            raw_t = m.get("text", "").strip()
            lex_res = self.lexicon.correct_ocr_text(raw_t)
            corrected_t = lex_res["corrected_text"]
            
            # Score candidate based on model confidence and lexicon corrections
            base_conf = float(m.get("confidence", 0.80))
            match_bonus = 0.08 if lex_res["lexicon_match_count"] > 0 else 0.0
            final_cand_score = min(1.0, base_conf + match_bonus)

            evaluated_candidates.append({
                "model_name": m_name,
                "raw_text": raw_t,
                "candidate": corrected_t,
                "confidence": final_cand_score,
                "lexicon_match_count": lex_res["lexicon_match_count"]
            })

        # Sort candidates by final score
        evaluated_candidates.sort(key=lambda x: x["confidence"], reverse=True)
        top_cand = evaluated_candidates[0]

        # Check for multi-model agreement
        cand_texts = [c["candidate"] for c in evaluated_candidates]
        supporting_models = [c["model_name"] for c in evaluated_candidates]

        if len(set(cand_texts)) == 1:
            return {
                "candidate": top_cand["candidate"],
                "agreement_score": 1.0,
                "supporting_models": supporting_models,
                "status": "ACCEPT",
                "agreement_status": "PERFECT_LEXICON_AGREEMENT"
            }

        return {
            "candidate": top_cand["candidate"],
            "agreement_score": round(top_cand["confidence"], 3),
            "supporting_models": supporting_models,
            "status": "ACCEPT" if top_cand["confidence"] >= 0.85 else "REVIEW_REQUIRED",
            "agreement_status": "LEXICON_OPTIMIZED_SELECTION",
            "fusion_details": evaluated_candidates
        }
