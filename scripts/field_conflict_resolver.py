import re

FREQ_CONFUSION_MAP = {
    "1-o-l": "1-0-1",
    "1-o-1": "1-0-1",
    "1-0-l": "1-0-1",
    "1-1-l": "1-1-1",
    "o-1-0": "0-1-0",
    "1-o-0": "1-0-0"
}

ROUTE_CONFUSION_MAP = {
    "lv": "IV",
    "iv": "IV",
    "im": "IM",
    "po": "PO",
    "oral": "Oral"
}

def resolve_field_conflict(field_name, trocr_val, paddle_val, vision_val=None, db_val=None, context_val=None):
    """
    Reconciles field evidence across multiple engines and sources without letting weak sources override explicit text.
    Returns dict containing resolved_value, confidence, source, and evidence_log.
    """
    candidates = []

    if trocr_val and trocr_val != "Not detected":
        candidates.append({"val": trocr_val, "source": "TROCR", "weight": 0.85})
    if paddle_val and paddle_val != "Not detected":
        candidates.append({"val": paddle_val, "source": "PADDLEOCR", "weight": 0.85})
    if db_val and db_val != "Not detected":
        candidates.append({"val": db_val, "source": "DATABASE", "weight": 0.90})
    if context_val and context_val != "Not detected":
        candidates.append({"val": context_val, "source": "DOSAGE_FORM_CONTEXT", "weight": 0.80})
    if vision_val and vision_val != "Not detected":
        candidates.append({"val": vision_val, "source": "VISION_LLM", "weight": 0.75})

    if not candidates:
        return {
            "resolved_value": "Not detected",
            "confidence": 0.0,
            "source": "NOT_AVAILABLE",
            "evidence_log": "No candidates present"
        }

    # 1. Check for multi-engine OCR agreement
    if trocr_val and paddle_val:
        t_clean = trocr_val.strip().lower()
        p_clean = paddle_val.strip().lower()

        # Handle known OCR character confusions
        t_mapped = FREQ_CONFUSION_MAP.get(t_clean, ROUTE_CONFUSION_MAP.get(t_clean, t_clean))
        p_mapped = FREQ_CONFUSION_MAP.get(p_clean, ROUTE_CONFUSION_MAP.get(p_clean, p_clean))

        if t_mapped == p_mapped:
            final_val = trocr_val if t_clean == t_mapped else (FREQ_CONFUSION_MAP.get(t_clean) or ROUTE_CONFUSION_MAP.get(t_clean))
            return {
                "resolved_value": final_val,
                "confidence": 0.96,
                "source": "OCR_CONSENSUS",
                "evidence_log": f"OCR agreement & character confusion normalized: TrOCR '{trocr_val}', Paddle '{paddle_val}' -> '{final_val}'"
            }

    # 2. Prefer explicit database evidence if present
    if db_val:
        return {
            "resolved_value": db_val,
            "confidence": 0.94,
            "source": "DATABASE",
            "evidence_log": f"Validated against Indian medicine database: '{db_val}'"
        }

    # 3. Prefer explicit OCR candidate
    top_cand = candidates[0]
    c_val = top_cand["val"].strip()
    c_norm = FREQ_CONFUSION_MAP.get(c_val.lower(), ROUTE_CONFUSION_MAP.get(c_val.lower(), c_val))

    return {
        "resolved_value": c_norm,
        "confidence": top_cand["weight"],
        "source": top_cand["source"],
        "evidence_log": f"Resolved from {top_cand['source']}: '{c_norm}'"
    }
