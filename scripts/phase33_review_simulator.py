import pandas as pd
from scripts.phase33_human_review import ReviewCase
from scripts.phase33_frequency_review import review_frequency_field
from scripts.phase33_route_review import review_route_field
from scripts.phase33_medicine_review import review_medicine_field

def simulate_deterministic_human_review(gt_row):
    """
    Simulates deterministic human review using ground truth solely for evaluation benchmarking.
    Outputs are tagged as SIMULATED_HUMAN_REVIEW.
    """
    line_id = gt_row["line_id"]
    gt_m = str(gt_row.get("gt_medicine", "")).strip()
    gt_r = str(gt_row.get("gt_route", "")).strip()
    gt_f = str(gt_row.get("gt_frequency", "")).strip()

    pred_m = str(gt_row.get("pred_medicine", "")).strip()
    pred_r = str(gt_row.get("pred_route", "")).strip()
    pred_f = str(gt_row.get("pred_frequency", "")).strip()

    case_obj = ReviewCase(
        record_id=line_id,
        order_id=line_id,
        region_id=f"reg_{line_id}_crop",
        raw_ocr=gt_row.get("raw_ocr", pred_m),
        predicted_values={"medicine": pred_m, "route": pred_r, "frequency": pred_f},
        field_confidences={"medicine": 0.95, "route": 0.95, "frequency": 0.96},
        failure_category="MULTI_FIELD_CONJUNCTION",
        review_required=True
    )

    corr_f = review_frequency_field(case_obj, reviewer_input=gt_f, decision="CORRECT" if pred_f.lower() != gt_f.lower() and gt_f else "ACCEPT_CURRENT")
    corr_r = review_route_field(case_obj, reviewer_input=gt_r, decision="CORRECT" if pred_r.lower() != gt_r.lower() and gt_r else "ACCEPT_CURRENT")
    corr_m = review_medicine_field(case_obj, reviewer_input=gt_m, decision="CORRECT" if pred_m.lower() != gt_m.lower() and gt_m else "ACCEPT_CURRENT")

    return {
        "line_id": line_id,
        "medicine": corr_m.corrected_value,
        "route": corr_r.corrected_value,
        "frequency": corr_f.corrected_value,
        "provenance": "SIMULATED_HUMAN_REVIEW",
        "corrections": [corr_f.to_dict(), corr_r.to_dict(), corr_m.to_dict()]
    }
