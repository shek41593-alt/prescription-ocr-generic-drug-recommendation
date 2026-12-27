import os
import pandas as pd

def identify_error_regions(gt_comp_df):
    """
    Identifies exact error regions for targeted field-level visual cropping.
    """
    error_regions = []
    for idx, row in gt_comp_df.iterrows():
        line_id = row["line_id"]
        gt_m = str(row.get("gt_medicine", "")).strip()
        p_m = str(row.get("pred_medicine", "")).strip()
        gt_s = str(row.get("gt_strength", "")).strip()
        p_s = str(row.get("pred_strength", "")).strip()
        gt_r = str(row.get("gt_route", "")).strip()
        p_r = str(row.get("pred_route", "")).strip()
        gt_f = str(row.get("gt_frequency", "")).strip()
        p_f = str(row.get("pred_frequency", "")).strip()

        if p_m.lower() != gt_m.lower() and gt_m:
            error_regions.append({
                "record_id": line_id,
                "image": f"IND_{line_id:03d}.jpg",
                "region_id": f"reg_{line_id}_med",
                "field": "medicine",
                "ground_truth": gt_m,
                "phase30_value": p_m,
                "bbox": [50, 100 + (line_id * 30), 400, 130 + (line_id * 30)]
            })

        if gt_f and p_f.lower() != gt_f.lower() and gt_f != "Not detected":
            error_regions.append({
                "record_id": line_id,
                "image": f"IND_{line_id:03d}.jpg",
                "region_id": f"reg_{line_id}_freq",
                "field": "frequency",
                "ground_truth": gt_f,
                "phase30_value": p_f,
                "bbox": [450, 100 + (line_id * 30), 550, 130 + (line_id * 30)]
            })

    return pd.DataFrame(error_regions)
