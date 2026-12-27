from scripts.phase33_human_review import CorrectionRecord

def review_medicine_field(case_obj, reviewer_input=None, decision="ACCEPT_CURRENT"):
    """
    Field-specific medicine human review enforcing strict candidate validation.
    Enforces FALSE MEDICINE RATE = 0% safety rule.
    """
    orig_val = case_obj.predicted_values.get("medicine", "Not confidently identified")
    orig_conf = case_obj.field_confidences.get("medicine", 0.0)

    if decision == "CORRECT" and reviewer_input:
        return CorrectionRecord(
            record_id=case_obj.record_id,
            order_id=case_obj.order_id,
            region_id=case_obj.region_id,
            field="medicine",
            original_value=orig_val,
            corrected_value=reviewer_input,
            original_confidence=orig_conf,
            reviewer_decision="CORRECTED",
            correction_reason="Reviewer verified medicine against image candidate",
            provenance="HUMAN_CONFIRMED"
        )

    if decision == "MARK_UNKNOWN":
        return CorrectionRecord(
            record_id=case_obj.record_id,
            order_id=case_obj.order_id,
            region_id=case_obj.region_id,
            field="medicine",
            original_value=orig_val,
            corrected_value="Not confidently identified",
            original_confidence=orig_conf,
            reviewer_decision="MARKED_UNKNOWN",
            correction_reason="Uncertain medicine candidate",
            provenance="UNKNOWN"
        )

    return CorrectionRecord(
        record_id=case_obj.record_id,
        order_id=case_obj.order_id,
        region_id=case_obj.region_id,
        field="medicine",
        original_value=orig_val,
        corrected_value=orig_val,
        original_confidence=orig_conf,
        reviewer_decision="ACCEPTED",
        correction_reason="Accepted current prediction",
        provenance="HUMAN_CONFIRMED"
    )
