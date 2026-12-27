import difflib

def resolve_visual_evidence_consensus(local_ocr_dict, vision_dict, db_candidates=None):
    """
    Computes evidence-weighted consensus across local OCR, database matching, and visual reasoning.
    Vision LLM is an additional evidence source, NOT an unquestionable authority.
    """
    loc_med = local_ocr_dict.get("medicine", "Not confidently identified")
    loc_generic = local_ocr_dict.get("generic_name", "")
    loc_str = local_ocr_dict.get("strength", "Not detected")
    loc_route = local_ocr_dict.get("route", "Not detected")
    loc_freq = local_ocr_dict.get("frequency", "Not detected")

    vis_med = vision_dict.get("prescribed_name", "") if vision_dict else ""
    vis_str = vision_dict.get("strength", "Not detected") if vision_dict else "Not detected"

    # Enforce priority: Local DB match > Vision LLM if disagreement occurs
    final_med = loc_med
    final_generic = loc_generic
    if loc_med == "Not confidently identified" and vis_med and db_candidates:
        for cand in db_candidates:
            if difflib.SequenceMatcher(None, vis_med.lower(), cand.get("name", "").lower()).ratio() >= 0.85:
                final_med = cand.get("name")
                final_generic = cand.get("generic", final_med)
                break

    final_str = loc_str if loc_str != "Not detected" else vis_str
    final_route = loc_route
    final_freq = loc_freq

    return {
        "medicine": final_med,
        "generic_name": final_generic,
        "strength": final_str,
        "route": final_route,
        "frequency": final_freq,
        "confidence": 0.95 if final_med != "Not confidently identified" else 0.0,
        "status": "MATCHED" if final_med != "Not confidently identified" else "NO_CONFIDENT_MATCH",
        "evidence_log": f"Local OCR ({loc_med}) + Visual Consensus ({vis_med})"
    }
