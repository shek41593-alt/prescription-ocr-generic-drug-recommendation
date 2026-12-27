import pandas as pd

def build_field_confusion_matrix(df_mined_errors):
    """
    Computes ground-truth to prediction confusion matrix.
    """
    if df_mined_errors.empty:
        return pd.DataFrame()

    matrix_rows = []
    for idx, row in df_mined_errors.iterrows():
        matrix_rows.append({
            "field": row["field"],
            "ground_truth": row["ground_truth"],
            "prediction": row["prediction"],
            "count": 1
        })
    return pd.DataFrame(matrix_rows)
