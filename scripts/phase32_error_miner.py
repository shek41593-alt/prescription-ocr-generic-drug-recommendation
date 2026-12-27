import os
import pandas as pd

def mine_benchmark_errors(p31_gt_path):
    """
    Read-only mining of benchmark field errors from Phase 31 comparison artifact.
    """
    if not os.path.exists(p31_gt_path):
        return pd.DataFrame()

    df = pd.read_csv(p31_gt_path)
    df.fillna("", inplace=True)

    error_records = []
    for idx, row in df.iterrows():
        line_id = row["line_id"]
        gt_m = str(row.get("gt_medicine", "")).strip()
        p_m = str(row.get("pred_medicine", "")).strip()
        gt_s = str(row.get("gt_strength", "")).strip()
        p_s = str(row.get("pred_strength", "")).strip()
        gt_r = str(row.get("gt_route", "")).strip()
        p_r = str(row.get("pred_route", "")).strip()
        gt_f = str(row.get("gt_frequency", "")).strip()
        p_f = str(row.get("pred_frequency", "")).strip()
        full_match = bool(row.get("is_full_line_match", False))

        if not full_match:
            if p_m.lower() != gt_m.lower() and gt_m:
                error_records.append({
                    "record_id": line_id,
                    "image": f"IND_{line_id:03d}.jpg",
                    "field": "medicine",
                    "ground_truth": gt_m,
                    "prediction": p_m,
                    "confidence": 0.95 if p_m != "Not confidently identified" else 0.0,
                    "provenance": "EXPLICIT_OCR"
                })
            if gt_f and p_f.lower() != gt_f.lower() and gt_f != "Not detected":
                error_records.append({
                    "record_id": line_id,
                    "image": f"IND_{line_id:03d}.jpg",
                    "field": "frequency",
                    "ground_truth": gt_f,
                    "prediction": p_f,
                    "confidence": 0.96,
                    "provenance": "OCR_NORMALIZED"
                })

    return pd.DataFrame(error_records)
