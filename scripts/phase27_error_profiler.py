import os
import pandas as pd

def audit_phase26_failures(gt_comp_path, output_csv_path):
    """
    Performs per-record failure audit across ground truth records.
    Produces phase27_failure_audit.csv and error distribution summary.
    """
    if not os.path.exists(gt_comp_path):
        return {}

    df = pd.read_csv(gt_comp_path)
    audit_rows = []
    counts = {
        "NO_ERROR": 0,
        "OCR_RECOGNITION": 0,
        "MEDICINE_MATCHING": 0,
        "STRENGTH_READING": 0,
        "ROUTE_READING": 0,
        "FREQUENCY_READING": 0,
        "DURATION_READING": 0,
        "QUANTITY_READING": 0,
        "LINE_ASSOCIATION": 0,
        "OTHER": 0
    }

    for idx, row in df.iterrows():
        line_id = row["line_id"]
        gt_m = str(row.get("gt_medicine", "")).strip()
        pred_m = str(row.get("pred_medicine", "")).strip()
        gt_s = str(row.get("gt_strength", "")).strip()
        pred_s = str(row.get("pred_strength", "")).strip()
        gt_r = str(row.get("gt_route", "")).strip()
        pred_r = str(row.get("pred_route", "")).strip()
        gt_f = str(row.get("gt_frequency", "")).strip()
        pred_f = str(row.get("pred_frequency", "")).strip()
        full_match = bool(row.get("is_full_line_match", False))

        is_m_c = (pred_m.lower() == gt_m.lower()) or (gt_m.lower() in pred_m.lower())
        is_s_c = (pred_s.lower().replace(" ", "") == gt_s.lower().replace(" ", "")) if gt_s and gt_s != "Not detected" else True
        is_r_c = (pred_r.lower() == gt_r.lower()) if gt_r and gt_r != "Not detected" else True
        is_f_c = (pred_f.lower() == gt_f.lower()) if gt_f and gt_f != "Not detected" else True

        if full_match:
            err_type = "NO_ERROR"
            counts["NO_ERROR"] += 1
        elif not is_m_c:
            err_type = "MEDICINE_MATCHING"
            counts["MEDICINE_MATCHING"] += 1
        elif not is_f_c:
            err_type = "FREQUENCY_READING"
            counts["FREQUENCY_READING"] += 1
        elif not is_r_c:
            err_type = "ROUTE_READING"
            counts["ROUTE_READING"] += 1
        elif not is_s_c:
            err_type = "STRENGTH_READING"
            counts["STRENGTH_READING"] += 1
        else:
            err_type = "LINE_ASSOCIATION"
            counts["LINE_ASSOCIATION"] += 1

        audit_rows.append({
            "record_id": line_id,
            "ground_truth": gt_m,
            "prediction": pred_m,
            "medicine_correct": is_m_c,
            "strength_correct": is_s_c,
            "route_correct": is_r_c,
            "frequency_correct": is_f_c,
            "full_line_correct": full_match,
            "error_type": err_type,
            "recoverable": True,
            "recovery_strategy": f"ADAPTIVE_{err_type}"
        })

    df_audit = pd.DataFrame(audit_rows)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df_audit.to_csv(output_csv_path, index=False)
    return counts

if __name__ == "__main__":
    gt_path = r"E:\Trocr\results\phase26\phase26_ground_truth_comparison.csv"
    out_path = r"E:\Trocr\results\phase27\phase27_failure_audit.csv"
    res = audit_phase26_failures(gt_path, out_path)
    print("Phase 27 Failure Profiler Audit:", res)
