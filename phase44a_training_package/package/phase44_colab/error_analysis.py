import json

def analyze_errors(gt_list, pred_list, sample_ids):
    records = []
    for sid, gt, pred in zip(sample_ids, gt_list, pred_list):
        if gt.strip() != pred.strip():
            error_type = "OCR_MISMATCH"
            if len(gt) != len(pred):
                error_type = "LENGTH_MISMATCH"
            records.append({
                "sample_id": sid,
                "ground_truth": gt,
                "prediction": pred,
                "error_type": error_type,
                "human_review_required": True
            })
    return records
