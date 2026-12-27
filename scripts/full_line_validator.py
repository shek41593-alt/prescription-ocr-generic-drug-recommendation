def validate_full_line_reconstruction(gt_row, pred_rec):
    """
    Validates full-line reconstruction status against ground truth.
    Returns status string: FULL_LINE_MATCH, FULL_LINE_PARTIAL, MULTI_FIELD_REVIEW, or NO_CONFIDENT_MATCH.
    """
    if pred_rec.get("status") in ("NO_CONFIDENT_MATCH", "FORMULATION_REVIEW_REQUIRED"):
        return "NO_CONFIDENT_MATCH"

    mismatches = 0

    # 1. Medicine match
    gt_med = str(gt_row.get("medicine", "")).strip().lower()
    pred_med = str(pred_rec.get("medicine", "")).strip().lower()
    if gt_med and not (pred_med == gt_med or (gt_med in pred_med)):
        mismatches += 1

    # 2. Strength match
    gt_str = str(gt_row.get("strength", "")).strip().lower().replace(" ", "")
    pred_str = str(pred_rec.get("strength", "")).strip().lower().replace(" ", "")
    if gt_str and gt_str != "notdetected" and pred_str != gt_str:
        mismatches += 1

    # 3. Route match
    gt_route = str(gt_row.get("route", "")).strip().lower()
    pred_route = str(pred_rec.get("route", "")).strip().lower()
    if gt_route and gt_route != "notdetected" and pred_route != gt_route:
        mismatches += 1

    # 4. Frequency match
    gt_freq = str(gt_row.get("frequency", "")).strip().lower()
    pred_freq = str(pred_rec.get("frequency", "")).strip().lower()
    if gt_freq and gt_freq != "notdetected" and pred_freq != gt_freq:
        mismatches += 1

    if mismatches == 0:
        return "FULL_LINE_MATCH"
    elif mismatches == 1:
        return "FULL_LINE_PARTIAL"
    else:
        return "MULTI_FIELD_REVIEW"
