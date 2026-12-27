import numpy as np
import pandas as pd

def calibrate_confidence_scores(eval_records):
    """
    Evaluates correlation between model confidence scores and empirical correctness.
    Buckets predictions into 0-50%, 50-60%, 60-70%, 70-80%, 80-90%, 90-100%.
    Calculates sample counts, correct predictions, and empirical accuracy per bucket.
    """
    buckets = [
        {"name": "0-50%", "min": 0.0, "max": 0.50},
        {"name": "50-60%", "min": 0.50, "max": 0.60},
        {"name": "60-70%", "min": 0.60, "max": 0.70},
        {"name": "70-80%", "min": 0.70, "max": 0.80},
        {"name": "80-90%", "min": 0.80, "max": 0.90},
        {"name": "90-100%", "min": 0.90, "max": 1.01}
    ]

    calibration_results = []

    fields = ["medicine", "generic", "strength", "route", "frequency"]

    for fld in fields:
        for b in buckets:
            b_name = b["name"]
            min_c = b["min"]
            max_c = b["max"]

            # Filter records in bucket range
            sub = [
                r for r in eval_records
                if min_c <= r.get(f"{fld}_confidence", r.get("confidence", 0.0)) < max_c
            ]

            count = len(sub)
            if count == 0:
                empirical_acc = "NOT ENOUGH DATA"
                correct = 0
            else:
                correct = sum(1 for r in sub if r.get(f"is_{fld}_correct", False))
                empirical_acc = round((correct / float(count)) * 100, 2)

            calibration_results.append({
                "field": fld,
                "confidence_bucket": b_name,
                "total_predictions": count,
                "correct_predictions": correct,
                "empirical_accuracy": empirical_acc
            })

    return pd.DataFrame(calibration_results)
