def classify_failure_taxonomy(field, gt_val, pred_val):
    """
    Classifies errors into structured failure taxonomy categories.
    """
    if field == "medicine":
        if pred_val == "Not confidently identified":
            return "MEDICINE_VISUAL_AMBIGUITY"
        return "MEDICINE_DATABASE_AMBIGUITY"

    if field == "frequency":
        if "1" in str(gt_val) and ("o" in str(pred_val).lower() or "l" in str(pred_val).lower()):
            return "FREQUENCY_OCR_CONFUSION"
        return "FREQUENCY_HANDWRITING_AMBIGUITY"

    if field == "route":
        return "ROUTE_OCR_CONFUSION"

    if field == "strength":
        return "STRENGTH_TOKENIZATION_ERROR"

    return "UNKNOWN_FAILURE"
