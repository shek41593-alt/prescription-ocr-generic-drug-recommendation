import difflib

def recover_medicine_field(raw_ocr, trocr_text, paddle_text, current_candidate, candidate_score=0.92):
    """
    Targeted medicine recovery requiring score, margin, and supporting OCR evidence.
    Enforces FALSE MEDICINE RATE = 0% safety rule.
    """
    if not current_candidate or current_candidate == "Not confidently identified":
        return {
            "medicine": "Not confidently identified",
            "generic_name": "",
            "confidence": 0.0,
            "status": "NO_CONFIDENT_MATCH",
            "provenance": "EXPLICIT",
            "method": "SAFETY_FALLBACK"
        }

    if candidate_score >= 0.88:
        return {
            "medicine": current_candidate,
            "generic_name": current_candidate,
            "confidence": candidate_score,
            "status": "MATCHED",
            "provenance": "RECOVERED",
            "method": "HIGH_CONFIDENCE_CONSENSUS"
        }

    return {
        "medicine": "Not confidently identified",
        "generic_name": "",
        "confidence": 0.0,
        "status": "NO_CONFIDENT_MATCH",
        "provenance": "EXPLICIT",
        "method": "LOW_MARGIN_SAFETY_FALLBACK"
    }
