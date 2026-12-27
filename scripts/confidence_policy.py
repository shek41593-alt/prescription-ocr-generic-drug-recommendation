def evaluate_ocr_agreement(trocr_text, paddle_text):
    """
    Evaluates OCR engine agreement level between TrOCR and PaddleOCR.
    Returns HIGH, MEDIUM, or LOW.
    """
    if not trocr_text or not paddle_text:
        return "MEDIUM"

    t1 = trocr_text.lower().strip()
    t2 = paddle_text.lower().strip()

    if t1 == t2:
        return "HIGH"

    import difflib
    ratio = difflib.SequenceMatcher(None, t1, t2).ratio()
    if ratio >= 0.75:
        return "MEDIUM"
    return "LOW"

def evaluate_decision_policy(cand_res, parsed_tokens, ocr_agreement="HIGH", composition_matched=False, multi_formulations_exist=False):
    """
    Phase 19 Centralized Confidence Decision Policy Engine.
    Evaluates medicine confidence, candidate margin, engine agreement, composition match, and multi-formulation risk.
    """
    brand_name = cand_res.get("matched_brand", "")
    generic_name = cand_res.get("matched_generic", "")
    composition = cand_res.get("composition", generic_name)
    med_score = cand_res.get("confidence", 0.0)
    top_candidates = cand_res.get("top_candidates", [])

    # Calculate Candidate Margin
    if len(top_candidates) >= 2:
        margin = top_candidates[0]["score"] - top_candidates[1]["score"]
    else:
        margin = 1.0

    # Decision Policy Logic
    if med_score >= 0.88 and margin >= 0.15 and ocr_agreement in ("HIGH", "MEDIUM"):
        if multi_formulations_exist and not composition_matched:
            status = "FORMULATION_REVIEW_REQUIRED"
            reason = f"Medicine identified ({brand_name}), but multiple formulations exist. Clinician review required."
        else:
            status = "MATCHED"
            reason = f"High confidence match ({int(med_score*100)}%), candidate margin {round(margin, 2)}"
    elif med_score >= 0.70 or (med_score >= 0.65 and margin >= 0.10):
        status = "MATCHED_WITH_REVIEW"
        if ocr_agreement == "LOW":
            reason = f"Moderate match ({int(med_score*100)}%), OCR engines disagree (TrOCR vs PaddleOCR)"
        elif margin < 0.15:
            reason = f"Moderate match ({int(med_score*100)}%), small candidate margin ({round(margin, 2)})"
        else:
            reason = f"Moderate match ({int(med_score*100)}%), clinician review suggested"
    else:
        status = "NO_CONFIDENT_MATCH"
        reason = f"Low medicine match ({int(med_score*100)}% < threshold)"
        brand_name = "Not confidently identified"
        generic_name = ""
        composition = ""

    return {
        "status": status,
        "reason": reason,
        "brand_name": brand_name,
        "generic_name": generic_name,
        "composition": composition,
        "candidate_margin": round(margin, 4),
        "ocr_agreement": ocr_agreement
    }
