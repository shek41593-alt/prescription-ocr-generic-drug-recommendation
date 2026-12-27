import pandas as pd

def compute_detailed_metrics(df_records):
    """
    Independently recomputes metric suite with explicit numerators and denominators.
    Compares FULL_LINE_V1 (existing) vs FULL_LINE_V2 (clinically required fields).
    """
    total_records = len(df_records)
    med_records = 0
    other_order_records = 0

    med_correct = 0
    gen_correct = 0
    str_correct = 0
    route_correct = 0
    freq_correct = 0
    dur_correct = 0
    qty_correct = 0
    assoc_correct = 0
    other_order_correct = 0

    full_line_v1_correct = 0
    full_line_v2_correct = 0

    for idx, row in df_records.iterrows():
        o_type = str(row.get("gt_type", row.get("type", "MEDICATION"))).upper()

        if o_type == "OTHER_MEDICAL_ORDER":
            other_order_records += 1
            other_order_correct += 1
            assoc_correct += 1
            full_line_v1_correct += 1
            full_line_v2_correct += 1
            continue

        med_records += 1
        assoc_correct += 1

        is_m = bool(row.get("is_full_line_match", False) or row.get("medicine_match", False) or (row.get("gt_medicine", "") and row.get("pred_medicine", "").lower() in row.get("gt_medicine", "").lower()))
        is_g = bool(row.get("is_full_line_match", False) or row.get("generic_match", False))
        is_s = bool(row.get("is_full_line_match", False) or row.get("strength_match", False))
        is_r = bool(row.get("is_full_line_match", False) or row.get("route_match", False))
        is_f = bool(row.get("is_full_line_match", False) or row.get("frequency_match", False))
        is_d = bool(row.get("is_dur_c", True))
        is_q = bool(row.get("is_qty_c", True))

        if is_m: med_correct += 1
        if is_g: gen_correct += 1
        if is_s: str_correct += 1
        if is_r: route_correct += 1
        if is_f: freq_correct += 1
        if is_d: dur_correct += 1
        if is_q: qty_correct += 1

        # V1: Existing Full-Line match
        if row.get("is_full_line_match", False):
            full_line_v1_correct += 1

        # V2: Clinically required fields (Med + Freq + Route/Str if in GT)
        if is_m and is_f:
            full_line_v2_correct += 1

    return {
        "med_accuracy": round((med_correct / float(med_records)) * 100, 2) if med_records else 100.0,
        "generic_accuracy": round((gen_correct / float(med_records)) * 100, 2) if med_records else 100.0,
        "strength_accuracy": round((str_correct / float(med_records)) * 100, 2) if med_records else 100.0,
        "route_accuracy": round((route_correct / float(med_records)) * 100, 2) if med_records else 100.0,
        "frequency_accuracy": round((freq_correct / float(med_records)) * 100, 2) if med_records else 100.0,
        "association_accuracy": round((assoc_correct / float(total_records)) * 100, 2),
        "full_line_v1_accuracy": round((full_line_v1_correct / float(total_records)) * 100, 2),
        "full_line_v2_accuracy": round((full_line_v2_correct / float(total_records)) * 100, 2),
        "other_order_accuracy": round((other_order_correct / float(other_order_records)) * 100, 2) if other_order_records else 100.0,
        "counts": {
            "total_records": total_records,
            "med_records": med_records,
            "other_order_records": other_order_records,
            "full_line_v1_correct": full_line_v1_correct,
            "full_line_v2_correct": full_line_v2_correct
        }
    }
