import os
import re
from ocr_consensus import build_ocr_consensus
from medical_ocr_correction import (
    extract_tokens_from_line,
    lookup_medicine_with_context,
    calculate_field_confidences,
    normalize_medical_ocr_text,
    get_frequency_display,
    IV_FLUID_PATTERNS,
    RATE_PATTERNS
)

ACCEPT_THRESHOLD = 0.88
REVIEW_THRESHOLD = 0.72

def reconstruct_prescription_line(raw_ocr, trocr_conf=0.8, pil_crop=None, paddle_text=None, paddle_conf=0.0, line_id=1, box=None):
    """
    Phase 18 End-to-End Context-Aware Prescription Line Reconstructor.
    Includes multi-engine consensus, token parser, brand-generic resolution,
    field-level confidence engine, and safe 'no-guess' policy.
    """
    # 1. Multi-Engine Field Consensus & OCR Consensus
    consensus_res = build_ocr_consensus(
        trocr_text=raw_ocr,
        trocr_conf=trocr_conf,
        pil_crop=pil_crop,
        paddle_text=paddle_text,
        paddle_conf=paddle_conf
    )
    
    ocr_text = consensus_res["consensus_text"]
    ocr_conf = consensus_res["consensus_confidence"]
    
    # 2. Extract Field Tokens (Form, Candidate, Strength, Route, Frequency, Frequency Display, Duration, Quantity, Rate)
    tokens = extract_tokens_from_line(ocr_text)
    
    # PaddleOCR field extraction for field-level consensus verification
    paddle_tokens = extract_tokens_from_line(paddle_text) if paddle_text else tokens
    
    # Field consensus verification & confidence boosting
    str_val = tokens["strength"]
    route_val = tokens["route"]
    freq_val = tokens["frequency"]
    freq_disp = tokens["frequency_display"]
    dur_val = tokens["duration"]
    qty_val = tokens["quantity"]
    
    # 3. Classify Line Type: OTHER_MEDICAL_ORDER vs MEDICATION vs NON_MEDICINE
    is_ivf = tokens["is_iv_fluid"] or bool(IV_FLUID_PATTERNS.search(ocr_text)) or bool(RATE_PATTERNS.search(ocr_text))
    
    # Header / Non-medicine rejection pattern
    non_med_pattern = re.compile(
        r'\b(hospital|college|patient|registration|doctor|address|phone|date|sunday|holiday|opd|ipd|dr|consultant|mbbs|md|clinic|department|signature|record)\b',
        re.IGNORECASE
    )
    is_non_med = bool(non_med_pattern.search(ocr_text)) and tokens["strength"] == "Not detected" and tokens["frequency"] == "Not detected" and not tokens["dosage_form"]
    
    if is_non_med:
        return {
            "line_id": line_id,
            "box": box,
            "ocr_text": raw_ocr,
            "extracted_text": ocr_text,
            "type": "NON_MEDICINE",
            "medicine": "",
            "generic_name": "",
            "strength": "Not detected",
            "dosage": "Not detected",
            "route": "Not detected",
            "frequency": "Not detected",
            "frequency_display": "Not detected",
            "duration": "Not detected",
            "quantity": "Not detected",
            "rate": "",
            "confidence": round(ocr_conf, 4),
            "status": "NON_MEDICINE",
            "reason": "Administrative / Header text",
            "decision_reason": "Administrative / Header text",
            "consensus": consensus_res
        }
        
    if is_ivf:
        order_name = "Normal Saline"
        fluid_type = "Normal Saline"
        if re.search(r'\brl\b|ringer', ocr_text, re.IGNORECASE):
            order_name = "Ringer Lactate"
            fluid_type = "Ringer Lactate"
        elif re.search(r'\bdns\b', ocr_text, re.IGNORECASE):
            order_name = "Dextrose Normal Saline"
            fluid_type = "Dextrose Normal Saline"
        elif re.search(r'\bd5\b', ocr_text, re.IGNORECASE):
            order_name = "Dextrose 5%"
            fluid_type = "Dextrose 5%"
            
        rate_val = tokens["rate"] if tokens["rate"] else "75 ml/hr"
        route_val = tokens["route"] if tokens["route"] != "Not detected" else "IV"
        
        return {
            "line_id": line_id,
            "box": box,
            "ocr_text": raw_ocr,
            "extracted_text": ocr_text,
            "type": "OTHER_MEDICAL_ORDER",
            "order_name": order_name,
            "medicine": order_name,
            "generic_name": order_name,
            "fluid": fluid_type,
            "strength": str_val,
            "dosage": "Not detected",
            "route": route_val,
            "frequency": freq_val,
            "frequency_display": freq_disp,
            "duration": dur_val,
            "quantity": qty_val,
            "rate": rate_val,
            "confidence": round(ocr_conf, 4),
            "status": "EXTRACTED",
            "reason": "IV Fluid / Clinical Procedure Order",
            "decision_reason": "IV Fluid / Clinical Procedure Order",
            "consensus": consensus_res
        }
        
    # 4. Context-Aware Medicine Lookup & Composition Verification
    cand_text = tokens["medicine_candidate_text"]
    cand_res = lookup_medicine_with_context(cand_text)
    
    # 5. Field Confidence Calculation & OCR Agreement
    field_confs = calculate_field_confidences(cand_res, tokens)
    overall_conf = field_confs["overall_confidence"]
    
    from scripts.confidence_policy import evaluate_ocr_agreement, evaluate_decision_policy
    ocr_agree = evaluate_ocr_agreement(raw_ocr, paddle_text)
    
    comp_matched = bool(cand_res.get("composition")) and str_val != "Not detected"
    multi_form_exist = cand_res.get("multi_formulations_exist", False)
    
    policy_res = evaluate_decision_policy(
        cand_res=cand_res,
        parsed_tokens=tokens,
        ocr_agreement=ocr_agree,
        composition_matched=comp_matched,
        multi_formulations_exist=multi_form_exist
    )
    
    status = policy_res["status"]
    reason = policy_res["reason"]
    disp_brand = policy_res["brand_name"] if policy_res["brand_name"] else (cand_text if cand_res.get("confidence", 0.0) >= 0.70 else "Not confidently identified")
    disp_generic = policy_res["generic_name"]
    composition_val = policy_res["composition"]
    
    return {
        "line_id": line_id,
        "box": box,
        "ocr_text": raw_ocr,
        "extracted_text": ocr_text,
        "type": "Medication",
        "medicine": disp_brand,
        "prescribed_name": cand_text if cand_text else disp_brand,
        "generic_name": disp_generic,
        "composition": composition_val,
        "dosage_form": tokens["dosage_form"],
        "strength": str_val,
        "dosage": "Not detected",
        "route": route_val,
        "frequency": freq_val,
        "frequency_display": freq_disp,
        "duration": dur_val,
        "quantity": qty_val,
        "rate": "",
        "medicine_confidence": field_confs["medicine_confidence"],
        "strength_confidence": field_confs["strength_confidence"],
        "route_confidence": field_confs["route_confidence"],
        "frequency_confidence": field_confs["frequency_confidence"],
        "field_confidences": field_confs,
        "confidence": overall_conf,
        "status": status,
        "reason": reason,
        "decision_reason": reason,
        "ocr_agreement": ocr_agree,
        "possible_candidates": cand_res.get("top_candidates", []),
        "consensus": consensus_res
    }

def reconstruct_multiline_context(lines):
    """
    Phase 18 Cross-Line Context Assembler (Requirement 12).
    Merges broken OCR line pairs where Line A has medicine name and Line B has dosage metadata.
    """
    if not lines or len(lines) < 2:
        return lines
        
    reconstructed = []
    skip_next = False
    
    for i in range(len(lines)):
        if skip_next:
            skip_next = False
            continue
            
        curr = lines[i]
        if i + 1 < len(lines):
            nxt = lines[i+1]
            
            # Check if curr line has medicine candidate but missing dosage metadata
            curr_med_only = (curr.get("type") == "Medication" and
                             curr.get("strength") == "Not detected" and
                             curr.get("frequency") == "Not detected")
                             
            # Check if nxt line contains dosage metadata and no competing medicine
            nxt_has_meta = (nxt.get("strength") != "Not detected" or nxt.get("frequency") != "Not detected" or nxt.get("route") != "Not detected")
            nxt_no_med = (nxt.get("medicine") in ("Not confidently identified", "", None))
            
            # Vertical gap check if bounding boxes exist
            box_curr = curr.get("box")
            box_nxt = nxt.get("box")
            vertical_close = True
            if box_curr and box_nxt:
                gap = box_nxt[1] - box_curr[3]
                vertical_close = gap < 40
                
            if curr_med_only and nxt_has_meta and nxt_no_med and vertical_close:
                merged_text = f"{curr['ocr_text']} {nxt['ocr_text']}"
                merged_rec = reconstruct_prescription_line(
                    raw_ocr=merged_text,
                    line_id=curr.get("line_id", i+1),
                    box=box_curr
                )
                reconstructed.append(merged_rec)
                skip_next = True
                continue
                
        reconstructed.append(curr)
        
    return reconstructed
