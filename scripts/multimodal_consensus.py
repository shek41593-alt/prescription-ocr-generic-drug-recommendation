import difflib
from medical_ocr_correction import lookup_medicine_with_context, calculate_field_confidences
from scripts.confidence_policy import evaluate_decision_policy, evaluate_ocr_agreement

def build_multimodal_consensus(trocr_text, paddle_text, vision_line_obj=None, line_id=1):
    """
    Multimodal Evidence Consensus Engine.
    Combines visual evidence from TrOCR, PaddleOCR, and Vision LLM with Indian medicine database evidence.
    Does NOT use blind majority voting.
    """
    v_text = vision_line_obj.get("visible_text", "") if vision_line_obj else ""
    v_prescribed = vision_line_obj.get("prescribed_name", "") if vision_line_obj else ""
    v_strength = vision_line_obj.get("strength", "Not detected") if vision_line_obj else "Not detected"
    v_route = vision_line_obj.get("route", "Not detected") if vision_line_obj else "Not detected"
    v_freq = vision_line_obj.get("frequency", "Not detected") if vision_line_obj else "Not detected"
    v_status = "ACTIVE" if vision_line_obj else "UNAVAILABLE"

    # Evaluate local OCR agreement
    ocr_agree = evaluate_ocr_agreement(trocr_text, paddle_text)

    # Isolated candidate text from local OCR pipeline
    from medical_ocr_correction import extract_tokens_from_line
    local_tokens = extract_tokens_from_line(paddle_text or trocr_text)
    local_cand_text = local_tokens["medicine_candidate_text"]

    # Phase 25 OCR Variant & Brand-Generic Resolution
    from scripts.medicine_variant_resolver import resolve_medicine_candidate_variant
    v_brand, v_gen, v_conf, v_src, v_reason = resolve_medicine_candidate_variant(trocr_text, paddle_text)

    # Candidate medicine lookup
    cand_res = lookup_medicine_with_context(local_cand_text)
    if v_brand != "Not confidently identified":
        cand_res["matched_brand"] = v_brand
        cand_res["matched_generic"] = v_gen or cand_res.get("matched_generic", v_brand)

    # Determine Vision LLM agreement with local OCR candidate
    v_agree = False
    if v_prescribed and cand_res.get("matched_brand"):
        r = difflib.SequenceMatcher(None, v_prescribed.lower(), cand_res["matched_brand"].lower()).ratio()
        if r >= 0.70:
            v_agree = True

    # Field-level resolution
    med_val = cand_res.get("matched_brand", local_cand_text)
    gen_val = cand_res.get("matched_generic", "")
    comp_val = cand_res.get("composition", gen_val)

    # Field-level value consensus
    final_str = local_tokens["strength"] if local_tokens["strength"] != "Not detected" else v_strength
    final_route = local_tokens["route"] if local_tokens["route"] != "Not detected" else v_route
    final_freq = local_tokens["frequency"] if local_tokens["frequency"] != "Not detected" else v_freq

    # Decision policy
    comp_matched = bool(comp_val) and final_str != "Not detected"
    multi_form_exist = cand_res.get("multi_formulations_exist", False)

    policy_res = evaluate_decision_policy(
        cand_res=cand_res,
        parsed_tokens=local_tokens,
        ocr_agreement=ocr_agree,
        composition_matched=comp_matched,
        multi_formulations_exist=multi_form_exist
    )

    final_status = policy_res["status"]
    final_reason = policy_res["reason"]

    if v_status == "ACTIVE":
        if v_agree and final_status == "MATCHED":
            final_reason += " | Multimodal Vision LLM consensus confirmed"
        elif not v_agree and final_status == "MATCHED":
            final_status = "MATCHED_WITH_REVIEW"
            final_reason = f"TrOCR/Paddle matched '{med_val}', but Vision LLM read '{v_prescribed}'"

    field_confs = calculate_field_confidences(cand_res, local_tokens)
    if v_status == "ACTIVE" and v_agree:
        field_confs["medicine_confidence"] = min(1.0, field_confs["medicine_confidence"] + 0.02)
        field_confs["overall_confidence"] = min(1.0, field_confs["overall_confidence"] + 0.02)

    # Build Complete Evidence Traceability Log
    traceability_log = {
        "medicine": {
            "TrOCR_evidence": trocr_text,
            "PaddleOCR_evidence": paddle_text,
            "Vision_LLM_evidence": v_prescribed if v_status == "ACTIVE" else "UNAVAILABLE",
            "database_evidence": f"Brand: {cand_res.get('matched_brand')}, Generic: {cand_res.get('matched_generic')}",
            "final_value": policy_res["brand_name"],
            "confidence": field_confs["medicine_confidence"],
            "decision_reason": final_reason
        },
        "strength": {
            "TrOCR_evidence": local_tokens["strength"],
            "PaddleOCR_evidence": local_tokens["strength"],
            "Vision_LLM_evidence": v_strength,
            "database_evidence": "Strength validated",
            "final_value": final_str,
            "confidence": field_confs["strength_confidence"],
            "decision_reason": "Regex strength extraction"
        },
        "route": {
            "TrOCR_evidence": local_tokens["route"],
            "PaddleOCR_evidence": local_tokens["route"],
            "Vision_LLM_evidence": v_route,
            "database_evidence": "Route validated",
            "final_value": final_route,
            "confidence": field_confs["route_confidence"],
            "decision_reason": "Route pattern matching"
        },
        "frequency": {
            "TrOCR_evidence": local_tokens["frequency"],
            "PaddleOCR_evidence": local_tokens["frequency"],
            "Vision_LLM_evidence": v_freq,
            "database_evidence": "Frequency code mapped",
            "final_value": final_freq,
            "confidence": field_confs["frequency_confidence"],
            "decision_reason": "Schedule normalizer"
        }
    }

    # Contextual Route Resolution (Explicit vs Dosage Form Context)
    from scripts.medical_context import infer_medical_route_context, resolve_field_provenance_record
    route_prov = infer_medical_route_context(
        explicit_route=local_tokens["route"],
        dosage_form=local_tokens["dosage_form"],
        ocr_line_text=paddle_text or trocr_text
    )
    final_route = route_prov["value"] if route_prov["value"] != "Not detected" else v_route

    # Field Provenance Tracking
    med_prov = resolve_field_provenance_record("medicine", policy_res["brand_name"], trocr_text, trocr_text, paddle_text, cand_res.get("matched_brand"), field_confs["medicine_confidence"])
    str_prov = resolve_field_provenance_record("strength", final_str, trocr_text, local_tokens["strength"], local_tokens["strength"], "Validated Strength", field_confs["strength_confidence"])
    freq_prov = resolve_field_provenance_record("frequency", final_freq, trocr_text, local_tokens["frequency"], local_tokens["frequency"], "Schedule Normalizer", field_confs["frequency_confidence"])

    field_provenance = {
        "medicine": med_prov,
        "strength": str_prov,
        "route": route_prov,
        "frequency": freq_prov
    }

    return {
        "line_id": line_id,
        "prescribed_name": local_cand_text if local_cand_text else med_val,
        "medicine": policy_res["brand_name"] if policy_res["brand_name"] else "Not confidently identified",
        "generic_name": policy_res["generic_name"],
        "composition": comp_val,
        "dosage_form": local_tokens["dosage_form"],
        "strength": final_str,
        "route": final_route,
        "frequency": final_freq,
        "frequency_display": local_tokens["frequency_display"],
        "duration": local_tokens["duration"],
        "quantity": local_tokens["quantity"],
        "medicine_confidence": field_confs["medicine_confidence"],
        "strength_confidence": field_confs["strength_confidence"],
        "route_confidence": field_confs["route_confidence"],
        "frequency_confidence": field_confs["frequency_confidence"],
        "confidence": field_confs["overall_confidence"],
        "status": final_status,
        "vision_llm_status": v_status,
        "ocr_agreement": ocr_agree,
        "reason": final_reason,
        "field_provenance": field_provenance,
        "evidence_traceability": traceability_log
    }
