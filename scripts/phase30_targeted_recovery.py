from scripts.phase30_frequency_recovery import recover_frequency_field
from scripts.phase30_route_recovery import recover_route_field
from scripts.phase30_strength_recovery import recover_strength_field
from scripts.phase30_medicine_recovery import recover_medicine_field
from scripts.phase30_field_consensus import compute_field_specific_consensus
from scripts.phase30_recovery_policy import apply_constrained_field_recovery

def execute_targeted_field_recovery(record_data):
    """
    Executes error-driven targeted recovery for individual fields.
    Enforces atomic field edits (No-Cascade Protection).
    """
    raw_ocr = record_data.get("raw_ocr", "")
    trocr_txt = record_data.get("trocr_text", "")
    paddle_txt = record_data.get("paddle_text", "")
    pred_med = record_data.get("pred_medicine", "")
    pred_str = record_data.get("pred_strength", "")
    pred_route = record_data.get("pred_route", "")
    pred_freq = record_data.get("pred_frequency", "")
    dosage_form = record_data.get("dosage_form", "")

    # Frequency Recovery
    rec_f_val, rec_f_prov, rec_f_method, rec_f_conf = recover_frequency_field(pred_freq)
    pol_f = apply_constrained_field_recovery("frequency", pred_freq, rec_f_val, rec_f_conf, rec_f_prov, rec_f_method)

    # Route Recovery
    rec_r_val, rec_r_prov, rec_r_method, rec_r_conf = recover_route_field(pred_route, dosage_form)
    pol_r = apply_constrained_field_recovery("route", pred_route, rec_r_val, rec_r_conf, rec_r_prov, rec_r_method)

    # Strength Recovery
    rec_s_val, rec_s_prov, rec_s_method, rec_s_conf = recover_strength_field(pred_str)
    pol_s = apply_constrained_field_recovery("strength", pred_str, rec_s_val, rec_s_conf, rec_s_prov, rec_s_method)

    # Medicine Recovery
    rec_m_res = recover_medicine_field(raw_ocr, trocr_txt, paddle_txt, pred_med)
    pol_m = apply_constrained_field_recovery("medicine", pred_med, rec_m_res["medicine"], rec_m_res["confidence"], rec_m_res["provenance"], rec_m_res["method"])

    consensus = compute_field_specific_consensus(
        {"medicine": pol_m["final_value"], "confidence": pol_m["confidence"], "provenance": pol_m["provenance"]},
        {"value": pol_s["final_value"], "confidence": pol_s["confidence"], "provenance": pol_s["provenance"]},
        {"value": pol_r["final_value"], "confidence": pol_r["confidence"], "provenance": pol_r["provenance"]},
        {"value": pol_f["final_value"], "confidence": pol_f["confidence"], "provenance": pol_f["provenance"]}
    )

    return {
        "medicine": consensus["medicine"]["value"],
        "strength": consensus["strength"]["value"],
        "route": consensus["route"]["value"],
        "frequency": consensus["frequency"]["value"],
        "consensus": consensus,
        "decisions": {
            "medicine": pol_m,
            "strength": pol_s,
            "route": pol_r,
            "frequency": pol_f
        }
    }
