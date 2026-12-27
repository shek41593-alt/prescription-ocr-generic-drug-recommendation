import pandas as pd

ALLOWED_ERROR_CATEGORIES = [
    "NO_ERROR",
    "OCR_RECOGNITION_ERROR",
    "MEDICINE_MATCHING_ERROR",
    "GENERIC_RESOLUTION_ERROR",
    "STRENGTH_EXTRACTION_ERROR",
    "ROUTE_EXTRACTION_ERROR",
    "FREQUENCY_EXTRACTION_ERROR",
    "DURATION_EXTRACTION_ERROR",
    "QUANTITY_EXTRACTION_ERROR",
    "LINE_ASSOCIATION_ERROR",
    "MULTI_FIELD_RECONSTRUCTION_ERROR",
    "OCR_ENGINE_CONFLICT",
    "VISION_LLM_CONFLICT",
    "INSUFFICIENT_EVIDENCE",
    "ORDER_BOUNDARY_ERROR",
    "METADATA_LEAKAGE",
    "WRONG_MEDICINE_ASSOCIATION",
    "MISSING_METADATA",
    "DUPLICATE_ORDER",
    "ORDER_MERGE_ERROR",
    "ORDER_SPLIT_ERROR",
    "CROSS_LINE_CONFLICT",
    "FIELD_ASSOCIATION_ERROR"
]

def norm_val(val):
    if not val or pd.isna(val) or str(val).strip().lower() in ["not detected", "none", "", "nan"]:
        return ""
    return str(val).strip().lower()

def norm_freq(f):
    if not f or str(f).strip().lower() in ["not detected", "none", "", "nan"]:
        return ""
    f_u = str(f).upper().strip()
    if f_u in ("OD", "1-0-0"): return "1-0-0"
    if f_u in ("BD", "BID", "1-0-1"): return "1-0-1"
    if f_u in ("TDS", "TID", "1-1-1"): return "1-1-1"
    return f_u

def localize_prescription_errors(gt_row, pred_rec):
    """
    Compares a single prediction against ground truth and generates an explicit error taxonomy classification.
    Returns list of assigned error category strings.
    """
    errors = []

    gt_type = gt_row.get("type", "MEDICATION")
    if gt_type == "OTHER_MEDICAL_ORDER":
        pred_type = pred_rec.get("type", "MEDICATION")
        if pred_type != "OTHER_MEDICAL_ORDER":
            errors.append("LINE_ASSOCIATION_ERROR")
        return errors if errors else ["NO_ERROR"]

    # 1. Medicine Matching Check
    gt_med = norm_val(gt_row.get("medicine"))
    pred_med = norm_val(pred_rec.get("medicine"))
    gt_status = gt_row.get("gt_status", "")

    if gt_status == "NO_CONFIDENT_MATCH" or gt_med == "not confidently identified":
        if pred_rec.get("status") not in ("NO_CONFIDENT_MATCH", "FORMULATION_REVIEW_REQUIRED"):
            errors.append("MEDICINE_MATCHING_ERROR")
    else:
        if gt_med and not (pred_med == gt_med or (gt_med in pred_med)):
            errors.append("MEDICINE_MATCHING_ERROR")

    # 2. Generic Name Check
    gt_gen = norm_val(gt_row.get("generic_name"))
    pred_gen = norm_val(pred_rec.get("generic_name"))
    if gt_gen and pred_gen and not (pred_gen.startswith(gt_gen) or gt_gen in pred_gen):
        errors.append("GENERIC_RESOLUTION_ERROR")

    # 3. Strength Check
    gt_str = norm_val(gt_row.get("strength"))
    pred_str = norm_val(pred_rec.get("strength"))
    if gt_str and pred_str.replace(" ", "") != gt_str.replace(" ", ""):
        errors.append("STRENGTH_EXTRACTION_ERROR")

    # 4. Route Check
    gt_route = norm_val(gt_row.get("route"))
    pred_route = norm_val(pred_rec.get("route"))
    if gt_route and pred_route != gt_route:
        errors.append("ROUTE_EXTRACTION_ERROR")

    # 5. Frequency Check
    gt_freq = norm_freq(gt_row.get("frequency"))
    pred_freq = norm_freq(pred_rec.get("frequency"))
    if gt_freq and pred_freq != gt_freq:
        errors.append("FREQUENCY_EXTRACTION_ERROR")

    # 6. Duration Check
    gt_dur = norm_val(gt_row.get("duration"))
    pred_dur = norm_val(pred_rec.get("duration"))
    if gt_dur and pred_dur != gt_dur:
        errors.append("DURATION_EXTRACTION_ERROR")

    # 7. Quantity Check
    gt_qty = norm_val(gt_row.get("quantity"))
    pred_qty = norm_val(pred_rec.get("quantity"))
    if gt_qty and pred_qty != gt_qty:
        errors.append("QUANTITY_EXTRACTION_ERROR")

    # Multi-field check
    if len(errors) > 1:
        errors.append("MULTI_FIELD_RECONSTRUCTION_ERROR")

    return errors if errors else ["NO_ERROR"]
