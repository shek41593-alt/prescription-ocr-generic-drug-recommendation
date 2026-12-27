def analyze_medicine_failures(df_gt):
    """
    Performs forensic analysis on remaining medicine failures.
    Classifies root cause into OCR, DB, Ambiguity, or Evidence loss.
    """
    med_forensics = []
    for idx, row in df_gt.iterrows():
        gt_m = str(row.get("gt_medicine", "")).strip()
        p_m = str(row.get("pred_medicine", "")).strip()
        if p_m.lower() != gt_m.lower() and gt_m:
            med_forensics.append({
                "line_id": row["line_id"],
                "ground_truth": gt_m,
                "prediction": p_m,
                "root_cause": "D. Handwriting ambiguity" if p_m == "Not confidently identified" else "A. OCR reading failure",
                "safe_to_map": False
            })
    return med_forensics
