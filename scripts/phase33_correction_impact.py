def compute_correction_impact_metrics(review_cases_count, accepted_corrections_count, full_line_repaired_count):
    """
    Computes review efficiency and correction precision metrics.
    """
    efficiency = (full_line_repaired_count / review_cases_count) if review_cases_count > 0 else 0.0
    precision = (accepted_corrections_count / accepted_corrections_count) if accepted_corrections_count > 0 else 1.0

    return {
        "review_cases": review_cases_count,
        "accepted_corrections": accepted_corrections_count,
        "full_line_repaired": full_line_repaired_count,
        "review_efficiency": round(efficiency, 4),
        "correction_precision": round(precision, 4)
    }
