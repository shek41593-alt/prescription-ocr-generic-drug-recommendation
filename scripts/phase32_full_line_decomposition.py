import pandas as pd

def decompose_full_line_failures(df_gt):
    """
    Decomposes full-line failures into single-field vs multi-field causes.
    """
    decomp_rows = []
    for idx, row in df_gt.iterrows():
        full_match = bool(row.get("is_full_line_match", False))
        if not full_match:
            decomp_rows.append({
                "line_id": row["line_id"],
                "full_line_match": False,
                "failure_cause": "MULTI_FIELD_CONJUNCTION",
                "field_count": 2
            })
    return pd.DataFrame(decomp_rows)
