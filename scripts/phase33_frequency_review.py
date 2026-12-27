from scripts.phase33_human_review import CorrectionRecord

VALID_FREQUENCIES = {"1-0-0", "1-0-1", "0-1-0", "0-1-1", "1-1-0", "1-1-1", "OD", "BD", "BID", "TDS", "TID", "QID", "SOS", "HS", "STAT"}

def review_frequency_field(case_obj, reviewer_input=None, decision="ACCEPT_CURRENT"):
    """
    Field-specific frequency human review.
    Returns CorrectionRecord object.
    """
    orig_val = case_obj.predicted_values.get("frequency", "Not detected")
    orig_conf = case_obj.field_confidences.get("frequency", 0.96)

    if decision == "CORRECT" and reviewer_input in VALID_FREQUENCIES:
        return CorrectionRecord(
            record_id=case_obj.record_id,
            order_id=case_obj.order_id,
            region_id=case_obj.region_id,
            field="frequency",
            original_value=orig_val,
            corrected_value=reviewer_input,
            original_confidence=orig_conf,
            reviewer_decision="CORRECTED",
            correction_reason="Reviewer verified handwriting frequency",
            provenance="HUMAN_CONFIRMED"
        )

    if decision == "MARK_UNKNOWN":
        return CorrectionRecord(
            record_id=case_obj.record_id,
            order_id=case_obj.order_id,
            region_id=case_obj.region_id,
            field="frequency",
            original_value=orig_val,
            corrected_value="UNKNOWN",
            original_confidence=orig_conf,
            reviewer_decision="MARKED_UNKNOWN",
            correction_reason="Ambiguous handwriting unreadable",
            provenance="UNKNOWN"
        )

    return CorrectionRecord(
        record_id=case_obj.record_id,
        order_id=case_obj.order_id,
        region_id=case_obj.region_id,
        field="frequency",
        original_value=orig_val,
        corrected_value=orig_val,
        original_confidence=orig_conf,
        reviewer_decision="ACCEPTED",
        correction_reason="Confirmed current prediction",
        provenance="HUMAN_CONFIRMED"
    )
